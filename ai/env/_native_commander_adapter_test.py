"""Offline contract and dispatch checks for NativeCommanderAdapter."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind, masked_valid)
from env.native_commander_adapter import (NATIVE_REPAIR,  # noqa: E402
                                          NativeCommanderAdapter,
                                          CommanderItem)


class FakeFastState:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.snapshot = self._snapshot()

    @staticmethod
    def _snapshot():
        houses = np.zeros((2, 16), dtype=np.uint32)
        houses[0, 0] = 0x100          # own house
        houses[0, 1] = 10000           # money
        houses[0, 4] = 2               # current player
        houses[1, 0] = 0x200          # enemy house
        objects = np.zeros((6, 16), dtype=np.uint32)
        # slot, self pointer, type pointer, house, x, y, health, flags
        objects[0, :7] = (0x1000, 0x3000, 0x100,
                          1 * 256, 1 * 256, 100, 1)
        objects[1, :7] = (0x1001, 0x3001, 0x100,
                          2 * 256, 2 * 256, 1000, 3)
        objects[2, :7] = (0x2000, 0x3002, 0x200,
                          5 * 256, 5 * 256, 200, 1 | (1 << 8))
        objects[3, :7] = (0x1002, 0x3003, 0x100,
                          1 * 256, 2 * 256, 200, 1)
        objects[4, :7] = (0x1003, 0x3004, 0x100,
                          4 * 256, 4 * 256, 100, 1 | 2)
        objects[5, :7] = (0x1004, 0x3005, 0x100,
                          6 * 256, 6 * 256, 100, 1 | 2)
        return {
            "seq": 77, "frame": 900, "map_seq": 4,
            "map_width": 8, "map_height": 8,
            "houses": houses, "objects": objects,
        }

    def read(self):
        return self.snapshot

    def read_map_grid(self):
        return {
            "map_seq": 4, "width": 8, "height": 8,
            "quick": np.ones((8, 8), dtype=np.uint8),
            "passability": np.zeros((8, 8), dtype=np.uint8),
            "tiberium_value": np.where(
                np.indices((8, 8))[0] == 4,
                np.where(np.indices((8, 8))[1] == 4, 100, 0), 0),
        }

    def enqueue_unit_order(self, action, objects, **kwargs):
        self.calls.append(("order", int(action), list(objects), kwargs))
        return len(self.calls)

    def enqueue_unit_mission(self, mission, objects, **kwargs):
        self.calls.append(("mission", int(mission), list(objects), kwargs))
        return len(self.calls)

    def enqueue_produce(self, ptr, array_index, rtti):
        self.calls.append(("produce", int(ptr), int(array_index), int(rtti)))
        return len(self.calls)


def main() -> int:
    fs = FakeFastState()
    items = [
        CommanderItem(10, 0x4000, 2, 3, QueueKind.VEHICLE, 500,
                      prerequisites=(-1,)),
        CommanderItem(11, 0x3001, 1, 2, QueueKind.BUILDING, 100,
                      is_refinery=True, prerequisites=(-1,)),
        CommanderItem(12, 0x4001, 4, 5, QueueKind.BUILDING, 1000,
                      is_base=True, prerequisites=(-1,)),
        CommanderItem(13, 0x3003, 6, 7, QueueKind.VEHICLE, 500,
                      "Test Deployer", prerequisites=(-1,)),
        CommanderItem(14, 0x3004, 8, 9, QueueKind.INFANTRY, 200, "GI",
                      prerequisites=(-1,)),
        CommanderItem(15, 0x3005, 10, 11, QueueKind.VEHICLE, 600,
                      "Sieged Deployer", prerequisites=(-1,)),
        # rulesmd pairs Cost>0 with an empty Prerequisite= for 51 types that no
        # factory can make (CIV1..CIVSF, COW, ALL, VLADIMIR, PENTGEN, PRES, the
        # three starting construction yards), and gives the engine's own junk a
        # Cost of 0 (TRUCKA, PTRUCK).  Both used to read as affordable.
        CommanderItem(16, 0x4002, 12, 13, QueueKind.INFANTRY, 10, "Civilian"),
        CommanderItem(17, 0x4003, 14, 15, QueueKind.VEHICLE, 0, "Truck",
                      prerequisites=(-1,)),
    ]
    adapter = NativeCommanderAdapter(
        fs, items=items,
        type_kinds={
            0x3000: QueueKind.INFANTRY,
            0x3001: QueueKind.BUILDING,
            0x3002: QueueKind.VEHICLE,
            0x3003: QueueKind.VEHICLE,
            0x3004: QueueKind.INFANTRY,
            0x3005: QueueKind.VEHICLE,
            0x4000: QueueKind.VEHICLE,
            0x4001: QueueKind.BUILDING,
        },
        deployable_names=["Test Deployer", "GI", "Sieged Deployer"],
    )
    mask = adapter.observe()
    assert adapter.generation == 77
    assert mask["unit_slot"][0] and mask["unit_slot"][3]
    assert not mask["unit_slot"][1]       # deployed refinery is not mobile
    assert mask["target_slot"][1] and mask["target_slot"][2]
    assert mask["mode"][int(CommandMode.MOVE)]
    assert mask["mode"][int(CommandMode.HARVEST)]
    assert mask["mode"][int(CommandMode.DEPLOY)]
    # Deployed own slots stay orderable for DEPLOY: the command toggles.
    assert adapter.deploy_slots == [3, 4, 5]
    assert mask["item_id"][10] and mask["item_id"][11]
    assert not mask["item_id"][16]        # no Prerequisite: nothing makes it
    assert not mask["item_id"][17]        # Cost 0: not for sale
    assert mask["group"][int(GroupMode.INFANTRY)]
    assert mask["group"][int(GroupMode.VEHICLES)]

    move = CommanderAction(
        mode=CommandMode.MOVE, group=GroupMode.SLOT,
        unit_slot=0, target_x=3, target_y=3)
    assert masked_valid(mask, move)
    result = adapter.translate(move, generation=77)
    assert result["ok"], result
    assert fs.calls[-1][0] == "order"
    assert fs.calls[-1][1] == 6
    assert fs.calls[-1][2] == [0x1000]
    assert fs.calls[-1][3]["x"] == 3 * 256 + 128

    attack = CommanderAction(
        mode=CommandMode.ATTACK, group=GroupMode.SLOT,
        unit_slot=0, target_slot=2)
    result = adapter.translate(attack)
    assert result["ok"], result
    assert fs.calls[-1][1] == 8
    assert fs.calls[-1][3]["target_object"] == 0x2000
    own_attack = CommanderAction(
        mode=CommandMode.ATTACK, group=GroupMode.SLOT,
        unit_slot=0, target_slot=1)
    result = adapter.translate(own_attack)
    assert not result["ok"] and "own object" in result["reason"]

    produce = CommanderAction(
        mode=CommandMode.PRODUCE, group=GroupMode.ALL,
        item_id=10, queue=QueueKind.VEHICLE)
    result = adapter.translate(produce)
    assert result["ok"], result
    assert fs.calls[-1] == ("produce", 0x4000, 2, 3)

    harvest = CommanderAction(
        mode=CommandMode.HARVEST, group=GroupMode.ALL)
    result = adapter.translate(harvest)
    assert result["ok"], result
    assert fs.calls[-1][0] == "mission"
    assert fs.calls[-1][1] == 10
    assert fs.calls[-1][3]["y"] == 4 * 256 + 128

    ret = CommanderAction(
        mode=CommandMode.RETURN, group=GroupMode.ALL, target_slot=1)
    result = adapter.translate(ret)
    assert result["ok"], result
    assert fs.calls[-1][1] == 12
    assert fs.calls[-1][3]["target_object"] == 0x1001

    deploy = CommanderAction(mode=CommandMode.DEPLOY, group=GroupMode.SLOT,
                             unit_slot=3)
    assert masked_valid(mask, deploy)
    result = adapter.translate(deploy)
    assert result["ok"], result
    assert fs.calls[-1][1] == 1              # UNIT_ACTION_DEPLOY
    assert fs.calls[-1][2] == [0x1002]
    assert fs.calls[-1][3]["has_coordinates"] is False
    result = adapter.translate(CommanderAction(
        mode=CommandMode.DEPLOY, group=GroupMode.SLOT, unit_slot=0))
    assert not result["ok"] and "no selected units" in result["reason"]

    # Slot 4 is a deployed GI, slot 5 a deployed vehicle.  They share one flag,
    # and neither accepts a move order: measured 2026-10-21, a deployed soldier
    # keeps mission Guard and gets no destination, while the identical MOVE on
    # the same unit before it deployed wrote both.  What stands it up is the
    # deploy command again, so deployed slots stay orderable for DEPLOY only.
    assert adapter.deploy_slots == [3, 4, 5]
    assert mask["unit_slot"][4] and mask["unit_slot"][5]
    gi_move = CommanderAction(mode=CommandMode.MOVE, group=GroupMode.SLOT,
                              unit_slot=4, target_x=3, target_y=3)
    result = adapter.translate(gi_move)
    assert not result["ok"] and "no selected units" in result["reason"]
    undeploy = CommanderAction(mode=CommandMode.DEPLOY, group=GroupMode.SLOT,
                               unit_slot=4)
    assert masked_valid(mask, undeploy)
    result = adapter.translate(undeploy)
    assert result["ok"], result
    assert fs.calls[-1][1] == 1              # the same toggle opcode
    assert fs.calls[-1][2] == [0x1003]

    # The state a real match reaches first: infantry deployed at contact and no
    # free one left.  The group head used to be derived from mobile_slots only,
    # which masked INFANTRY off exactly when standing the army up was the one
    # action that still worked -- every soldier frozen in the sandbag pose.
    objects = fs.snapshot["objects"]
    objects[0, 1] = 0x3004      # slot 0 is a GI too ...
    objects[0, 6] = 1 | 2       # ... and it has just sat down
    mask = adapter.observe()
    assert 0 not in adapter.mobile_slots
    assert adapter.deploy_slots == [0, 3, 4, 5]
    assert mask["group"][int(GroupMode.INFANTRY)]
    stand_up = CommanderAction(mode=CommandMode.DEPLOY,
                               group=GroupMode.INFANTRY)
    assert masked_valid(mask, stand_up)
    result = adapter.translate(stand_up)
    assert result["ok"], result
    assert fs.calls[-1][1] == 1              # the toggle, over both soldiers
    assert fs.calls[-1][2] == [0x1000, 0x1003]

    stale = adapter.translate(move, generation=76)
    assert not stale["ok"] and "stale" in stale["reason"]
    blocked = CommanderAction(
        mode=CommandMode.MOVE, group=GroupMode.SLOT,
        unit_slot=0, target_x=99, target_y=99)
    assert not adapter.translate(blocked)["ok"]

    # Sidebar wrench.  rulesmd ``Strength`` is the only max health the bridge
    # has (the snapshot carries current health), so the catalog item has to
    # carry it; the repair target is addressed by the structure's own cell.
    fs_rep = FakeFastState()
    fs_rep.snapshot["objects"][1, 5] = 400          # refinery at 400/2000
    repair_items = [
        CommanderItem(20, 0x3001, 1, 2, QueueKind.BUILDING, 2000,
                      strength=2000, name="Allied Refinery"),
        CommanderItem(21, 0x4001, 4, 5, QueueKind.BUILDING, 1000,
                      strength=1000, name="Construction Yard", is_base=True),
        CommanderItem(22, 0x4002, 6, 7, QueueKind.BUILDING, 800,
                      strength=1200, name="Service Depot"),
    ]
    rep = NativeCommanderAdapter(
        fs_rep, items=repair_items,
        type_kinds={0x3001: QueueKind.BUILDING, 0x4002: QueueKind.BUILDING})
    mask_rep = rep.observe()
    assert rep.repair_slots == [1], rep.repair_slots
    assert mask_rep["mode"][int(CommandMode.REPAIR)]
    wrench = CommanderAction(mode=CommandMode.REPAIR, group=GroupMode.ALL,
                             target_x=2, target_y=2)
    assert masked_valid(mask_rep, wrench)
    assert not rep.translate(CommanderAction(
        mode=CommandMode.REPAIR, group=GroupMode.ALL,
        target_x=3, target_y=3))["ok"]           # nothing damaged there
    result = rep.translate(wrench)
    assert result["ok"], result
    assert fs_rep.calls[-1][0] == "order"
    assert fs_rep.calls[-1][1] == NATIVE_REPAIR
    assert fs_rep.calls[-1][3]["target_object"] == 0x1001
    # A structure at full health is not a repair target.
    fs_rep.snapshot["objects"][1, 5] = 2000
    assert rep.observe()["mode"][int(CommandMode.REPAIR)] == 0
    assert rep.repair_slots == []

    # The bridge passes the wrench state explicitly (engine builds before
    # r46b only recorded a network event; the native entry is
    # BuildingClass::SetRepairState).  A press stays on while the structure is
    # still damaged: r47 released it after 600 flat frames and cut the repairs
    # that were working (P4 86% -> 20%).
    fs_rep.snapshot["objects"][1, 5] = 400
    fs_rep.snapshot["frame"] = 900
    rep._wrench_on.clear()                          # fresh building, fresh state
    rep.observe()
    assert rep.repair_slots == [1] and rep.wrench_on == frozenset()
    assert rep.translate(wrench)["ok"]
    assert rep.wrench_on == frozenset({0x1001})
    result = rep.translate(wrench)
    assert not result["ok"] and "already on" in result["reason"]
    fs_rep.snapshot["objects"][1, 5] = 500          # HP climbing: still on
    fs_rep.snapshot["frame"] = 1600
    rep.observe()
    assert 0x1001 in rep.wrench_on
    fs_rep.snapshot["frame"] = 1600 + 600           # flat, still damaged: on
    rep.observe()
    assert 0x1001 in rep.wrench_on
    # Whole: the engine has already ended the mode, so no off order is spent.
    fs_rep.snapshot["objects"][1, 5] = 2000
    rep.observe()
    assert rep.wrench_on == frozenset()

    # Thin bank: the press is switched off (state 0) instead of draining
    # production (r46b: 741 -> 1 credits with the wrench left running), and
    # refused while cash stays under the floor.
    fs_rep.snapshot["objects"][1, 5] = 400
    fs_rep.snapshot["houses"][0, 1] = 10000
    rep.observe()
    assert rep.translate(wrench)["ok"]               # a press resumes it
    fs_rep.snapshot["houses"][0, 1] = 100
    rep.observe()                                    # cash below the floor
    assert rep.wrench_on == frozenset()
    assert fs_rep.calls[-1][0] == "order"
    assert fs_rep.calls[-1][1] == NATIVE_REPAIR
    assert fs_rep.calls[-1][3]["target_object"] == 0x1001
    assert fs_rep.calls[-1][3]["wrench_off"] is True
    assert rep.repair_slots == []                    # no dead wrench button
    result = rep.translate(wrench)
    assert not result["ok"] and "masked" in result["reason"]

    # Depot dock.  r37 (2026-10-24) accepted 15 Mission::Repair orders and
    # carried none onto the pad: every later group order re-targeted the
    # vehicle.  The adapter now holds a docked vehicle out of every order pool
    # until the pad is done, and takes one vehicle at a time.
    fs_dock = FakeFastState()
    obj = fs_dock.snapshot["objects"]
    obj[0, 1] = 0x5000
    obj[0, 5] = 40                                  # damaged vehicle
    obj[1, :7] = (0x1101, 0x5001, 0x100,
                  3 * 256, 3 * 256, 800, 1)         # Service Depot at (3,3)
    obj[2, :7] = (0x1102, 0x5000, 0x100,
                  6 * 256, 6 * 256, 50, 1)          # second damaged vehicle
    dock = NativeCommanderAdapter(
        fs_dock,
        items=[CommanderItem(30, 0x5000, 1, 1, QueueKind.VEHICLE, 700,
                             strength=100, name="Grizzly"),
               CommanderItem(31, 0x5001, 2, 2, QueueKind.BUILDING, 800,
                             strength=800, name="Service Depot")],
        type_kinds={0x5000: QueueKind.VEHICLE, 0x5001: QueueKind.BUILDING})
    mask_d = dock.observe()
    assert dock.damaged_vehicle_slots == [0, 2], dock.damaged_vehicle_slots
    press = CommanderAction(mode=CommandMode.REPAIR, group=GroupMode.SLOT,
                            unit_slot=0, target_x=3, target_y=3)
    assert masked_valid(mask_d, press)
    result = dock.translate(press)
    assert result["ok"], result
    assert fs_dock.calls[-1][0] == "mission"
    # Repair(20), not Enter or Move: r43 probed the engine's own mission on the
    # sent vehicle and Enter(7) arrived as Move(2) then Guard(5) at 1.0-1.4
    # cells with flat HP, so Enter never docks.  Repair is the mission whose
    # handler drives a vehicle onto a UnitRepair pad.
    assert fs_dock.calls[-1][1] == 20
    assert fs_dock.calls[-1][3]["target_object"] == 0x1101
    # The pad, not the depot's object cell: the object row holds the north-west
    # corner of the foundation and [GADEPT] blocks that west column.  r44 aimed
    # at every footprint cell in turn and the vehicle's HP only climbed on
    # anchor + (1,1), so that is the cell the order must name.
    assert fs_dock.calls[-1][3]["has_coordinates"] is True
    assert fs_dock.calls[-1][3]["x"] == 4 * 256 + 128
    assert fs_dock.calls[-1][3]["y"] == 4 * 256 + 128
    assert "repair-vehicle[4,4]" == result["reason"]
    assert dock.docked_vehicle_slots == [0]
    assert 0 not in dock.mobile_slots
    assert not dock.translate(press)["ok"]           # already on its way
    result = dock.translate(CommanderAction(
        mode=CommandMode.REPAIR, group=GroupMode.SLOT, unit_slot=2,
        target_x=3, target_y=3))
    assert not result["ok"] and "depot busy" in result["reason"]
    mask_d = dock.observe()                          # lock outlives a snapshot
    assert 0 not in dock.mobile_slots and not mask_d["unit_slot"][0]
    assert 2 in dock.mobile_slots
    obj[0, 5] = 100                                  # pad finished the job
    mask_d = dock.observe()
    assert dock.docked_vehicle_slots == []
    assert 0 in dock.mobile_slots and mask_d["unit_slot"][0]

    print("NATIVE_COMMANDER_ADAPTER_OK",
          "generation=%d" % adapter.generation,
          "calls=%d" % len(fs.calls))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
