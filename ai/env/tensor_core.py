"""RA2 ML-native micro-simulator (Tensor Core prototype).

This is intentionally not a full RA2 clone yet.  It establishes the ML-facing
contract that the native-oracle side must converge to:

  entity state  [B, N, F]
  player state  [B, P, G]
  actions       [B, N] + [B, P]
  observation   [B, C, H, W] + [B, D]

Every rule kernel below is written as tensor operations and has no per-batch or
per-entity Python loop.  The first supported subset is movement, attack,
production and economy for a fixed basic-course scenario.  Damage uses the
original rulesmd `Warhead.Verses[target armor]` multiplier when the manifest
provides it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from .pathfinding import PathError, a_star


NOOP = 0
MOVE = 1
ATTACK = 2
STOP = 3
HARVEST = 4
RETURN = 5
N_ENTITY_ACTIONS = 6
N_GLOBAL_OBS = 19
TICKS_PER_STEP = 10.0

IDLE = 0
MOVE_MISSION = 1
ATTACK_MISSION = 2
HARVEST_MISSION = 3
RETURN_MISSION = 4

# Type ids used by the prototype.  Values are deliberately simple and are
# replaced by extracted rulesmd data once the parser is connected.
INFANTRY = 0
TANK = 1
BUILDING = 2
N_TYPES = 3


@dataclass
class TensorCoreConfig:
    batch_size: int = 64
    max_entities: int = 128
    players: int = 2
    grid: int = 64
    map_width: int = 64
    map_height: int = 64
    # Deprecated square-map compatibility alias.  New code must use
    # map_width/map_height; when supplied this overrides both dimensions.
    map_cells: Optional[int] = field(
        default=None, repr=False, compare=False)
    max_steps: int = 300
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    infantry_id: int = 0
    tank_id: int = 1
    building_id: int = 2
    # [General] values from rulesmd.ini.  These are the native
    # HouseClass::CalcProductionSpeed inputs, not a guessed multiplier.
    min_low_power_production_speed: float = 0.5
    max_low_power_production_speed: float = 0.8
    low_power_penalty_modifier: float = 1.0
    multiple_factory: float = 0.8
    ore_value: float = 1.0
    harvest_rate: float = 1.0
    # Optional global-grid A* route driver.  The default tensor kernel stays
    # fully batched; single-row/native bridges can opt into exact routes.
    use_global_path: bool = False
    path_max_expansions: int = 500_000

    def __post_init__(self) -> None:
        if self.map_cells is not None:
            self.map_width = int(self.map_cells)
            self.map_height = int(self.map_cells)
        if self.map_width <= 0 or self.map_height <= 0:
            raise ValueError("map_width/map_height must be positive")
        if self.grid <= 0:
            raise ValueError("grid must be positive")


@dataclass(frozen=True)
class EntityTypeSpec:
    name: str
    max_hp: float
    speed: float
    range: float
    damage: float
    cooldown: float
    cost: float
    build_time: float
    is_building: bool
    value: float
    armor: str = ""
    primary: str = ""
    prerequisite: str = ""
    factory: str = ""
    power: float = 0.0
    build_cat: str = ""
    display_name: str = ""
    section: str = ""
    armor_id: int = -1
    weapon: str = ""
    warhead: str = ""
    verses: tuple[float, ...] = (1.0,) * 11
    burst: float = 1.0
    minimum_range: float = 0.0
    projectile: str = ""
    weapon_speed: float = 0.0
    cell_spread: float = 0.0
    percent_at_max: float = 1.0
    prone_damage: float = 1.0
    affects_allies: bool = False
    powered: bool = False
    powered_special: bool = False
    storage: float = 0.0
    harvester: bool = False
    refinery: bool = False


DEFAULT_TYPES = (
    EntityTypeSpec("infantry", 100.0, 0.25, 4.0, 15.0, 2.0,
                   100.0, 8.0, False, 2.0),
    EntityTypeSpec("tank", 400.0, 0.35, 5.0, 30.0, 3.0,
                   300.0, 16.0, False, 5.0),
    EntityTypeSpec("building", 1000.0, 0.0, 0.0, 0.0, 0.0,
                   0.0, 0.0, True, 12.0),
)


def load_type_specs(path: str | Path) -> tuple[EntityTypeSpec, ...]:
    """Load a data-driven type table (rulesmd extractor target format)."""
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = loaded.get("types") if isinstance(loaded, dict) else loaded
    if not isinstance(rows, list) or not rows:
        raise ValueError("type table must be a non-empty JSON list")
    specs = []
    for r in rows:
        verses = tuple(float(x) for x in r.get("verses", (1.0,) * 11))
        if len(verses) < 11:
            verses += (1.0,) * (11 - len(verses))
        specs.append(EntityTypeSpec(
            name=str(r["name"]),
            max_hp=float(r["max_hp"]),
            speed=float(r["speed"]),
            range=float(r["range"]),
            damage=float(r["damage"]),
            cooldown=float(r["cooldown"]),
            cost=float(r["cost"]),
            build_time=float(r["build_time"]),
            is_building=bool(r["is_building"]),
            value=float(r["value"]),
            armor=str(r.get("armor", "")),
            primary=str(r.get("primary", "")),
            prerequisite=str(r.get("prerequisite", "")),
            factory=str(r.get("factory", "")),
            power=float(r.get("power", 0.0)),
            build_cat=str(r.get("build_cat", "")),
            display_name=str(r.get("display_name", "")),
            section=str(r.get("section", "")),
            armor_id=int(r.get("armor_id", -1)),
            weapon=str(r.get("weapon", r.get("primary", ""))),
            warhead=str(r.get("warhead", "")),
            verses=verses[:11],
            burst=float(r.get("burst", 1.0)),
            minimum_range=float(r.get("minimum_range", 0.0)),
            projectile=str(r.get("projectile", "")),
            weapon_speed=float(r.get("weapon_speed", 0.0)),
            cell_spread=float(r.get("cell_spread", 0.0)),
            percent_at_max=float(r.get("percent_at_max", 1.0)),
            prone_damage=float(r.get("prone_damage", 1.0)),
            affects_allies=bool(r.get("affects_allies", False)),
            powered=bool(r.get("powered", False)),
            powered_special=bool(r.get("powered_special", False)),
            storage=float(r.get("storage", 0.0)),
            harvester=bool(r.get("harvester", False)),
            refinery=bool(r.get("refinery", False)),
        ))
    return tuple(specs)


@dataclass
class TensorState:
    type_id: torch.Tensor       # [B,N] long, -1 = empty
    owner: torch.Tensor         # [B,N] long, -1 = empty
    hp: torch.Tensor            # [B,N] float
    max_hp: torch.Tensor        # [B,N] float
    x: torch.Tensor             # [B,N] float, cell coordinates
    y: torch.Tensor
    dest_x: torch.Tensor
    dest_y: torch.Tensor
    path_x: torch.Tensor        # [B,N] next waypoint; dest when no route
    path_y: torch.Tensor
    target: torch.Tensor        # [B,N] long, -1 = none
    cooldown: torch.Tensor      # [B,N] float
    ammo: torch.Tensor          # [B,N] float, native ammo counter (0=unknown/none)
    burst_left: torch.Tensor    # [B,N] long, remaining shots in burst
    burst_timer: torch.Tensor   # [B,N] float, inter-shot delay
    burst_index: torch.Tensor   # [B,N] long, native burst phase [0,Burst)
    mission: torch.Tensor       # [B,N] long
    alive: torch.Tensor         # [B,N] bool
    proj_alive: torch.Tensor    # [B,N] bool, one projectile slot per shooter
    proj_owner: torch.Tensor    # [B,N] long
    proj_type: torch.Tensor     # [B,N] long
    proj_target: torch.Tensor   # [B,N] long
    proj_timer: torch.Tensor    # [B,N] float
    proj_x: torch.Tensor        # [B,N] float
    proj_y: torch.Tensor        # [B,N] float
    money: torch.Tensor         # [B,P] float
    income: torch.Tensor        # [B,P] float
    prod_type: torch.Tensor     # [B,P] long, -1 = idle
    prod_timer: torch.Tensor    # [B,P] float
    step: torch.Tensor          # [B] long
    done: torch.Tensor          # [B] bool
    winner: torch.Tensor        # [B] long, -1 = undecided/draw
    player_team: torch.Tensor   # [B,P] long
    passable: torch.Tensor      # [B,H,W] bool; static map collision mask
    power_out: torch.Tensor     # [B,P] positive generation
    power_drain: torch.Tensor   # [B,P] positive consumption
    power_ratio: torch.Tensor   # [B,P] clamp(out/drain, 0, 1)
    power_ratio_exact: torch.Tensor  # [B,P] native ratio overrides derivation
    cargo: torch.Tensor         # [B,N] ore carried by harvesters
    ore: torch.Tensor           # [B,H,W] harvestable resource field

    def to(self, device: torch.device) -> "TensorState":
        for name, value in vars(self).items():
            setattr(self, name, value.to(device))
        return self


class TypeTable:
    """Device-resident unit/building stats (indexed by type_id)."""

    def __init__(self, device: torch.device,
                 specs: Optional[tuple[EntityTypeSpec, ...]] = None) -> None:
        self.specs = specs or DEFAULT_TYPES
        self.n_types = len(self.specs)
        self.names = [s.name for s in self.specs]
        self.sections = [s.section or s.name for s in self.specs]
        self.section_to_id = {
            section.lower(): i for i, section in enumerate(self.sections)
            if section
        }
        f = lambda values: torch.tensor(values, dtype=torch.float32,
                                         device=device)
        self.max_hp = f([s.max_hp for s in self.specs])
        self.speed = f([s.speed for s in self.specs])
        self.range = f([s.range for s in self.specs])
        self.damage = f([s.damage for s in self.specs])
        self.cooldown = f([s.cooldown for s in self.specs])
        self.cost = f([s.cost for s in self.specs])
        self.build_time = f([s.build_time for s in self.specs])
        self.is_building = torch.tensor([s.is_building for s in self.specs],
                                         dtype=torch.bool, device=device)
        self.value = f([s.value for s in self.specs])
        self.armor_id = torch.tensor(
            [max(0, s.armor_id) for s in self.specs],
            dtype=torch.long, device=device,
        )
        self.verses = torch.tensor(
            [s.verses for s in self.specs],
            dtype=torch.float32, device=device,
        )
        self.burst = f([s.burst for s in self.specs])
        self.minimum_range = f([s.minimum_range for s in self.specs])
        self.weapon_speed = f([s.weapon_speed for s in self.specs])
        self.cell_spread = f([s.cell_spread for s in self.specs])
        self.percent_at_max = f([s.percent_at_max for s in self.specs])
        self.affects_allies = torch.tensor(
            [s.affects_allies for s in self.specs],
            dtype=torch.bool, device=device,
        )
        self.powered = torch.tensor(
            [s.powered for s in self.specs],
            dtype=torch.bool, device=device,
        )
        self.powered_special = torch.tensor(
            [s.powered_special for s in self.specs],
            dtype=torch.bool, device=device,
        )
        self.storage = f([s.storage for s in self.specs])
        self.harvester = torch.tensor(
            [s.harvester for s in self.specs],
            dtype=torch.bool, device=device,
        )
        self.refinery = torch.tensor(
            [s.refinery for s in self.specs],
            dtype=torch.bool, device=device,
        )
        self.power = f([s.power for s in self.specs])
        factory_names = [s.factory.strip().lower() for s in self.specs]
        self.factory_names = factory_names
        factory_map = {"": 0}
        for name in factory_names:
            if name and name not in factory_map:
                factory_map[name] = len(factory_map)
        self.factory_ids = torch.tensor(
            [factory_map[name] for name in factory_names],
            dtype=torch.long, device=device,
        )
        prereq_rows: list[list[int]] = []
        ignored = {"power", "gacnst", "nacnst", "any"}
        for spec in self.specs:
            ids = []
            for token in spec.prerequisite.split(","):
                key = token.strip().lower()
                if not key or key in ignored:
                    continue
                if key in self.section_to_id:
                    ids.append(self.section_to_id[key])
            prereq_rows.append(ids)
        width = max((len(ids) for ids in prereq_rows), default=0)
        ids_tensor = torch.full(
            (self.n_types, max(1, width)), -1,
            dtype=torch.long, device=device,
        )
        for t, ids in enumerate(prereq_rows):
            if ids:
                ids_tensor[t, :len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=device)
        self.prereq_ids = ids_tensor
        self.prereq_mask = self.prereq_ids >= 0


class TensorCore:
    """Batched, fixed-step RTS micro-simulator."""

    def __init__(self, cfg: TensorCoreConfig, seed: int = 0,
                 type_specs: Optional[tuple[EntityTypeSpec, ...]] = None) -> None:
        self.cfg = cfg
        if cfg.players > 2:
            raise ValueError("prototype Tensor Core supports at most two teams")
        self.device = torch.device(cfg.device)
        self._routes: dict[tuple[int, int], tuple[list[tuple[int, int]], int]] = {}
        self.types = TypeTable(self.device, type_specs)
        names = self.types.names
        self._infantry_id = (cfg.infantry_id
                             if 0 <= cfg.infantry_id < self.types.n_types
                             else (names.index("infantry")
                                   if "infantry" in names else 0))
        self._tank_id = (cfg.tank_id
                         if 0 <= cfg.tank_id < self.types.n_types
                         else (names.index("tank") if "tank" in names else 1))
        self._building_id = (cfg.building_id
                             if 0 <= cfg.building_id < self.types.n_types
                             else (names.index("building")
                                   if "building" in names else 2))
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        margin_x = min(10.0, max(0.0, (cfg.map_width - 1) * 0.5))
        margin_y = min(10.0, max(0.0, (cfg.map_height - 1) * 0.5))
        self._base = torch.tensor(
            [[margin_x, margin_y],
             [cfg.map_width - 1 - margin_x,
              cfg.map_height - 1 - margin_y]],
            dtype=torch.float32, device=self.device,
        )[:cfg.players]
        self._passable_template: Optional[torch.Tensor] = None
        self._ore_template: Optional[torch.Tensor] = None
        self._move_dirs = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0],
             [0.70710677, 0.70710677], [0.70710677, -0.70710677],
             [-0.70710677, 0.70710677], [-0.70710677, -0.70710677]],
            dtype=torch.float32, device=self.device,
        )
        self.state = self.reset()

    # ------------------------------------------------------------------
    # reset / layout
    # ------------------------------------------------------------------
    def reset(self) -> TensorState:
        c = self.cfg
        B, N, P = c.batch_size, c.max_entities, c.players
        H, W = c.map_height, c.map_width
        dev = self.device
        zf = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=dev)
        zl = lambda *shape: torch.zeros(*shape, dtype=torch.long, device=dev)
        zbool = lambda *shape: torch.zeros(*shape, dtype=torch.bool, device=dev)
        if self._passable_template is None:
            passable = torch.ones((B, H, W), dtype=torch.bool, device=dev)
        else:
            passable = self._passable_template.clone()
        if self._ore_template is None:
            ore = zf(B, H, W)
        else:
            ore = self._ore_template.clone()
        s = TensorState(
            type_id=torch.full((B, N), -1, dtype=torch.long, device=dev),
            owner=torch.full((B, N), -1, dtype=torch.long, device=dev),
            hp=zf(B, N), max_hp=zf(B, N), x=zf(B, N), y=zf(B, N),
            dest_x=zf(B, N), dest_y=zf(B, N),
            path_x=zf(B, N), path_y=zf(B, N),
            target=torch.full((B, N), -1, dtype=torch.long, device=dev),
            cooldown=zf(B, N), ammo=zf(B, N),
            burst_left=zl(B, N), burst_timer=zf(B, N),
            burst_index=zl(B, N),
            mission=zl(B, N), alive=zbool(B, N),
            proj_alive=zbool(B, N),
            proj_owner=torch.full((B, N), -1, dtype=torch.long, device=dev),
            proj_type=torch.full((B, N), -1, dtype=torch.long, device=dev),
            proj_target=torch.full((B, N), -1, dtype=torch.long, device=dev),
            proj_timer=zf(B, N), proj_x=zf(B, N), proj_y=zf(B, N),
            money=torch.full((B, P), 1000.0, dtype=torch.float32, device=dev),
            income=torch.full((B, P), 1.0, dtype=torch.float32, device=dev),
            prod_type=torch.full((B, P), -1, dtype=torch.long, device=dev),
            prod_timer=zf(B, P), step=zl(B), done=zbool(B), winner=zl(B),
            player_team=torch.arange(P, dtype=torch.long, device=dev)
            .unsqueeze(0).expand(B, -1).clone(),
            passable=passable,
            power_out=zf(B, P),
            power_drain=zf(B, P),
            power_ratio=torch.ones((B, P), dtype=torch.float32, device=dev),
            power_ratio_exact=zbool(B, P),
            cargo=zf(B, N),
            ore=ore,
        )
        self._routes.clear()
        # One base + four units per player.  This loop is reset-only and small;
        # step() itself stays fully batched.
        for p in range(P):
            bx, by = self._base[p].tolist()
            slots = [p, P + p * 6, P + p * 6 + 1,
                     P + p * 6 + 2, P + p * 6 + 3]
            if slots[-1] >= N:
                raise ValueError("max_entities too small for prototype layout")
            s.type_id[:, slots[0]] = self._building_id
            s.owner[:, slots[0]] = p
            s.hp[:, slots[0]] = s.max_hp[:, slots[0]] = \
                self.types.max_hp[self._building_id]
            s.x[:, slots[0]] = bx
            s.y[:, slots[0]] = by
            s.alive[:, slots[0]] = True
            for i, slot in enumerate(slots[1:]):
                typ = self._tank_id if i % 2 else self._infantry_id
                s.type_id[:, slot] = typ
                s.owner[:, slot] = p
                s.hp[:, slot] = s.max_hp[:, slot] = self.types.max_hp[typ]
                s.x[:, slot] = bx + (i - 1) * 1.5
                s.y[:, slot] = by + (i % 2) * 1.5
                s.alive[:, slot] = True
        self.state = s
        self._recompute_power()
        return s

    def _recompute_power(self) -> None:
        """Derive building power output/drain from the current state."""
        s = self.state
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        built = self.types.is_building[typ]
        value = torch.where(
            built, self.types.power[typ], torch.zeros_like(s.hp))
        value = value * s.alive.float()
        P = self.cfg.players
        players = torch.arange(P, device=self.device).view(1, P, 1)
        owned = (s.owner.unsqueeze(1) == players).float()
        value = value.unsqueeze(1) * owned
        s.power_out = value.clamp_min(0.0).sum(dim=2)
        s.power_drain = (-value).clamp_min(0.0).sum(dim=2)
        derived_ratio = torch.where(
            s.power_drain > 0.0,
            (s.power_out / s.power_drain.clamp_min(1e-6)).clamp(0.0, 1.0),
            torch.ones_like(s.power_out),
        )
        s.power_ratio = torch.where(
            s.power_ratio_exact, s.power_ratio, derived_ratio)

    def production_speed(self) -> torch.Tensor:
        """Return per-player production speed multipliers.

        This mirrors the native ``HouseClass::CalcProductionSpeed`` chain:

        ``1 - (1 - power_ratio) * LowPowerPenaltyModifier``

        with rules bounds ``MinLowPowerProductionSpeed`` /
        ``MaxLowPowerProductionSpeed`` and a cumulative
        ``MultipleFactory`` discount for every extra factory.  The returned
        value is a speed factor; production timers should be decremented by
        this amount per Tensor Core step.
        """
        s = self.state
        c = self.cfg
        p = s.power_ratio.clamp(0.0, 1.0)
        speed = 1.0 - (1.0 - p) * float(c.low_power_penalty_modifier)
        speed = speed.clamp_min(float(c.min_low_power_production_speed))
        speed = torch.where(
            (p < 1.0) & (speed >= float(c.max_low_power_production_speed)),
            torch.full_like(speed, float(c.max_low_power_production_speed)),
            speed,
        )
        # The native path has a defensive 0.01 fallback; keep the same
        # degenerate-value behavior explicit.
        speed = torch.where(speed == 0.0, torch.full_like(speed, 0.01), speed)

        typ = s.type_id.clamp(0, self.types.n_types - 1)
        built = self.types.is_building[typ]
        has_factory = built & (self.types.factory_ids[typ] > 0)
        # Count only factories matching the player's current production
        # category, as FactoryClass does for a production queue.
        prod_bt = s.prod_type.clamp(0, self.types.n_types - 1)
        required = self.types.factory_ids[prod_bt]
        players = torch.arange(c.players, device=self.device).view(1, 1, -1)
        factory_count = (
            has_factory.unsqueeze(2) &
            (self.types.factory_ids[typ].unsqueeze(2) ==
             required.unsqueeze(1)) &
            (s.owner.unsqueeze(2) == players) &
            s.alive.unsqueeze(2)
        ).sum(dim=1).to(torch.float32)
        extra = (factory_count - 1.0).clamp_min(0.0)
        # Native CalcProductionSpeed multiplies the *build time* by
        # MultipleFactory for each extra factory; the equivalent speed
        # multiplier is its reciprocal.
        factory_factor = torch.pow(
            torch.full_like(extra, float(c.multiple_factory)), extra
        ).clamp_min(1e-6)
        return speed / factory_factor

    def set_passable(self, mask: torch.Tensor) -> None:
        """Install a static collision mask of shape ``[H,W]`` or ``[B,H,W]``.

        The mask is retained across full and row-level resets.  This method
        copies its input, so later caller-side mutation cannot leak into the
        simulator.
        """
        c = self.cfg
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        expected_hw = (c.map_height, c.map_width)
        if tuple(mask.shape) == expected_hw:
            mask = mask.unsqueeze(0).expand(c.batch_size, -1, -1)
        elif tuple(mask.shape) != (c.batch_size, *expected_hw):
            raise ValueError(
                f"passable mask must be {expected_hw} or "
                f"{(c.batch_size, *expected_hw)}, got {tuple(mask.shape)}")
        self._passable_template = mask.clone()
        self.state.passable.copy_(self._passable_template)
        self._routes.clear()

    def set_ore(self, ore: torch.Tensor) -> None:
        """Install an ore field of shape ``[H,W]`` or ``[B,H,W]``.

        Values are storage units, not credits.  ``1`` unit becomes
        ``cfg.ore_value`` credits when unloaded at a refinery.
        """
        c = self.cfg
        value = torch.as_tensor(ore, dtype=torch.float32,
                                device=self.device)
        expected_hw = (c.map_height, c.map_width)
        if tuple(value.shape) == expected_hw:
            value = value.unsqueeze(0).expand(c.batch_size, -1, -1)
        elif tuple(value.shape) != (c.batch_size, *expected_hw):
            raise ValueError(
                f"ore field must be {expected_hw} or "
                f"{(c.batch_size, *expected_hw)}, got {tuple(value.shape)}")
        self._ore_template = value.clone()
        self.state.ore.copy_(self._ore_template)

    def reset_rows(self, rows: torch.Tensor) -> None:
        """Reset selected batch rows without rebuilding the whole batch."""
        if rows.dtype != torch.bool or rows.shape != (self.cfg.batch_size,):
            raise ValueError("rows must be a bool tensor [B]")
        if not bool(rows.any()):
            return
        old = self.state
        fresh = self.reset()
        for name, src in vars(fresh).items():
            dst = getattr(old, name)
            mask = rows
            for _ in range(dst.dim() - 1):
                mask = mask.unsqueeze(-1)
            setattr(old, name, torch.where(mask, src, dst))
        self.state = old

    def _free_slots(self) -> torch.Tensor:
        """[B,P] first free entity slot per player."""
        s = self.state
        B, N, P = self.cfg.batch_size, self.cfg.max_entities, self.cfg.players
        free = ~s.alive
        out = torch.full((B, P), -1, dtype=torch.long, device=self.device)
        for p in range(P):
            slot = free.float().argmax(dim=1)
            has = free.any(dim=1)
            out[:, p] = torch.where(has, slot, out[:, p])
            free.scatter_(1, slot.unsqueeze(1), False)
        return out

    def _plan_global_routes(self, move_mask: torch.Tensor) -> None:
        """Install A* waypoints for a single-row bridge/test rollout.

        This is opt-in and deliberately limited to ``batch_size == 1``.  A
        production training batch keeps the tensorized local-steering path;
        the Native Oracle can use this exact global route without changing
        the native command contract.
        """
        if not self.cfg.use_global_path or self.cfg.batch_size != 1:
            return
        s = self.state
        p = s.passable[0].detach().cpu().numpy()
        active = move_mask[0].detach().cpu().numpy().nonzero()[0].tolist()
        if not active:
            return
        xs = s.x[0].detach().cpu().tolist()
        ys = s.y[0].detach().cpu().tolist()
        dxs = s.dest_x[0].detach().cpu().tolist()
        dys = s.dest_y[0].detach().cpu().tolist()
        for i in active:
            start = (int(xs[i]), int(ys[i]))
            goal = (int(dxs[i]), int(dys[i]))
            try:
                route = a_star(
                    p, start, goal, diagonal=True,
                    max_expansions=int(self.cfg.path_max_expansions))
            except (PathError, ValueError):
                self._routes.pop((0, int(i)), None)
                continue
            if len(route) <= 1:
                self._routes.pop((0, int(i)), None)
                continue
            self._routes[(0, int(i))] = (route, 1)
            s.path_x[0, i] = float(route[1][0]) + 0.5
            s.path_y[0, i] = float(route[1][1]) + 0.5

    def _advance_global_routes(self, moved: torch.Tensor) -> None:
        if not self.cfg.use_global_path or self.cfg.batch_size != 1:
            return
        if not self._routes:
            return
        s = self.state
        xs = s.x[0].detach().cpu().tolist()
        ys = s.y[0].detach().cpu().tolist()
        for key in list(self._routes):
            b, i = key
            if not bool(moved[b, i]):
                continue
            route, index = self._routes[key]
            cell = (int(xs[i]), int(ys[i]))
            if cell != route[index]:
                continue
            index += 1
            if index >= len(route):
                self._routes.pop(key, None)
                s.path_x[b, i] = s.dest_x[b, i]
                s.path_y[b, i] = s.dest_y[b, i]
            else:
                self._routes[key] = (route, index)
                s.path_x[b, i] = float(route[index][0]) + 0.5
                s.path_y[b, i] = float(route[index][1]) + 0.5

    def _plan_economy_dests(self) -> None:
        """Choose a resource or refinery target for active harvesters.

        This is intentionally limited to resource missions; the ordinary
        training path has no harvesters and therefore no Python-side loop.
        """
        s = self.state
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        harvester = self.types.harvester[typ] & s.alive
        if not bool(harvester.any()):
            return
        for b in range(self.cfg.batch_size):
            for i in torch.nonzero(harvester[b]).flatten().tolist():
                mission = int(s.mission[b, i])
                if mission not in (HARVEST_MISSION, RETURN_MISSION):
                    continue
                owner = int(s.owner[b, i])
                x = float(s.x[b, i])
                y = float(s.y[b, i])
                if mission == HARVEST_MISSION:
                    cells = torch.nonzero(s.ore[b] > 1e-6, as_tuple=False)
                    if cells.numel() == 0:
                        s.mission[b, i] = IDLE
                        continue
                    px = cells[:, 1].float() + 0.5
                    py = cells[:, 0].float() + 0.5
                    d2 = (px - x) ** 2 + (py - y) ** 2
                    j = int(d2.argmin())
                    dx, dy = float(px[j]), float(py[j])
                else:
                    refs = (
                        self.types.refinery[typ[b]] & s.alive[b] &
                        (s.owner[b] == owner)
                    )
                    slots = torch.nonzero(refs).flatten()
                    if slots.numel() == 0:
                        s.mission[b, i] = IDLE
                        continue
                    rx = s.x[b, slots]
                    ry = s.y[b, slots]
                    d2 = (rx - x) ** 2 + (ry - y) ** 2
                    j = int(d2.argmin())
                    dx = float(rx[j])
                    dy = float(ry[j])
                s.dest_x[b, i] = dx
                s.dest_y[b, i] = dy
                s.path_x[b, i] = dx
                s.path_y[b, i] = dy
                self._routes.pop((b, int(i)), None)

    def _resolve_economy(self) -> None:
        """Load ore, fill harvester cargo, and unload at a refinery."""
        s = self.state
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        harvester = self.types.harvester[typ] & s.alive
        if not bool(harvester.any()):
            return
        for b in range(self.cfg.batch_size):
            for i in torch.nonzero(harvester[b]).flatten().tolist():
                mission = int(s.mission[b, i])
                if mission == HARVEST_MISSION:
                    cx = int(float(s.x[b, i]))
                    cy = int(float(s.y[b, i]))
                    if not (0 <= cx < self.cfg.map_width and
                            0 <= cy < self.cfg.map_height):
                        continue
                    if float(s.ore[b, cy, cx]) <= 1e-6:
                        continue
                    capacity = float(self.types.storage[typ[b, i]])
                    if capacity <= 0.0:
                        continue
                    take = min(float(self.cfg.harvest_rate),
                               float(s.ore[b, cy, cx]),
                               max(0.0, capacity - float(s.cargo[b, i])))
                    if take <= 0.0:
                        continue
                    s.ore[b, cy, cx] -= take
                    s.cargo[b, i] += take
                    if float(s.cargo[b, i]) >= capacity - 1e-6:
                        s.mission[b, i] = RETURN_MISSION
                elif mission == RETURN_MISSION:
                    # A refinery is considered reached within one cell.
                    dx = abs(float(s.x[b, i]) - float(s.dest_x[b, i]))
                    dy = abs(float(s.y[b, i]) - float(s.dest_y[b, i]))
                    if max(dx, dy) <= 0.75 and float(s.cargo[b, i]) > 0.0:
                        owner = int(s.owner[b, i])
                        if 0 <= owner < self.cfg.players:
                            s.money[b, owner] += (
                                float(s.cargo[b, i]) * float(self.cfg.ore_value))
                        s.cargo[b, i] = 0.0
                        s.mission[b, i] = IDLE

    # ------------------------------------------------------------------
    # masking / policy helpers
    # ------------------------------------------------------------------
    def action_mask(self) -> torch.Tensor:
        s = self.state
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        built = self.types.is_building[typ]
        enemy_alive = (s.alive.unsqueeze(2) &
                       (s.owner.unsqueeze(1) != s.owner.unsqueeze(2))).any(1)
        m = torch.zeros((*s.alive.shape, N_ENTITY_ACTIONS),
                        dtype=torch.bool, device=self.device)
        # Empty slots must still have a legal no-op action; callers can
        # ignore them with the entity mask if needed.
        m[..., NOOP] = True
        m[..., MOVE] = s.alive & ~built
        m[..., ATTACK] = s.alive & ~built & enemy_alive
        m[..., STOP] = s.alive & ~built
        m[..., HARVEST] = s.alive & ~built & self.types.harvester[typ]
        m[..., RETURN] = s.alive & ~built & self.types.harvester[typ]
        return m

    def random_actions(self):
        s = self.state
        B, N = s.alive.shape
        act = torch.randint(0, N_ENTITY_ACTIONS, (B, N), device=self.device)
        act = torch.where(s.alive, act, torch.zeros_like(act))
        move = torch.stack((
            torch.randint(0, self.cfg.map_width, (B, N),
                          device=self.device),
            torch.randint(0, self.cfg.map_height, (B, N),
                          device=self.device),
        ), dim=-1).float()
        target = torch.randint(0, N, (B, N), device=self.device)
        target = torch.where(s.alive, target, -1)
        build = torch.randint(-1, self.types.n_types,
                              (B, self.cfg.players),
                              device=self.device)
        return act, move, target, build

    def sample_actions(self, mask: Optional[torch.Tensor] = None):
        """Sample actions from the legal-action mask (training helper)."""
        s = self.state
        B, N = s.alive.shape
        if mask is None:
            mask = self.action_mask()
        scores = torch.rand(mask.shape, device=self.device)
        scores = torch.where(mask, scores, torch.full_like(scores, -1.0))
        act = scores.argmax(dim=-1)
        act = torch.where(mask.any(dim=-1), act,
                          torch.zeros_like(act))
        move = torch.stack((
            torch.randint(0, self.cfg.map_width, (B, N),
                          device=self.device),
            torch.randint(0, self.cfg.map_height, (B, N),
                          device=self.device),
        ), dim=-1).float()
        target = torch.randint(0, N, (B, N), device=self.device)
        buildable = (~self.types.is_building).nonzero(as_tuple=False).flatten()
        if int(buildable.numel()) == 0:
            build = torch.full((B, self.cfg.players), -1,
                               dtype=torch.long, device=self.device)
        else:
            pick = torch.randint(0, int(buildable.numel()),
                                 (B, self.cfg.players), device=self.device)
            build = buildable[pick]
        return act, move, target, build

    def tech_unlocked(self, state: Optional[TensorState] = None) -> torch.Tensor:
        """Return [B,P,T] prerequisite gate from living owned structures."""
        s = state or self.state
        B, P, T = self.cfg.batch_size, self.cfg.players, self.types.n_types
        type_id = s.type_id.clamp(0, T - 1)
        onehot = F.one_hot(type_id, num_classes=T).float()
        alive = s.alive.float()
        by_type = torch.zeros((B, P, T), dtype=torch.float32,
                              device=self.device)
        for p in range(P):
            owned = alive * (s.owner == p).float()
            by_type[:, p] = (onehot * owned.unsqueeze(-1)).sum(dim=1)
        required = by_type[:, :, self.types.prereq_ids.clamp_min(0)]
        has = (required > 0.0) | ~self.types.prereq_mask
        return has.all(dim=-1)

    # ------------------------------------------------------------------
    # one fixed tick
    # ------------------------------------------------------------------
    def step(self, entity_action: torch.Tensor,
             move_target: torch.Tensor,
             attack_target: torch.Tensor,
             build_type: torch.Tensor,
             build_x: Optional[torch.Tensor] = None,
             build_y: Optional[torch.Tensor] = None) -> TensorState:
        """Advance one fixed tick.

        ``build_x``/``build_y`` are optional ``[B,P]`` placement targets for
        completed building production; blocked targets fall back to the
        player's base coordinate.
        """
        s = self.state
        B, N, P = self.cfg.batch_size, self.cfg.max_entities, self.cfg.players
        dev = self.device
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        built = self.types.is_building[typ]
        alive = s.alive
        act = entity_action.clamp(0, N_ENTITY_ACTIONS - 1)

        # 1) apply explicit commands
        move_mask = alive & (act == MOVE) & ~built
        attack_mask = alive & (act == ATTACK) & ~built
        stop_mask = alive & (act == STOP)
        harvest_mask = alive & (act == HARVEST) & self.types.harvester[typ]
        return_mask = alive & (act == RETURN) & self.types.harvester[typ]
        s.dest_x = torch.where(
            move_mask, move_target[..., 0].clamp(0, self.cfg.map_width - 1),
            s.dest_x)
        s.dest_y = torch.where(
            move_mask, move_target[..., 1].clamp(0, self.cfg.map_height - 1),
            s.dest_y)
        s.path_x = torch.where(move_mask, s.dest_x, s.path_x)
        s.path_y = torch.where(move_mask, s.dest_y, s.path_y)
        self._plan_global_routes(move_mask)
        s.mission = torch.where(
            harvest_mask, torch.full_like(s.mission, HARVEST_MISSION),
            s.mission)
        s.mission = torch.where(
            return_mask, torch.full_like(s.mission, RETURN_MISSION),
            s.mission)
        s.mission = torch.where(move_mask, torch.full_like(s.mission, MOVE_MISSION),
                                s.mission)
        s.target = torch.where(attack_mask, attack_target.clamp(-1, N - 1),
                               s.target)
        s.target = torch.where(stop_mask, torch.full_like(s.target, -1), s.target)
        s.mission = torch.where(stop_mask, torch.full_like(s.mission, IDLE),
                                s.mission)
        self._plan_economy_dests()

        # 2) target acquisition (nearest living enemy), fully batched
        pos = torch.stack((s.x, s.y), dim=-1)
        dxy = pos.unsqueeze(2) - pos.unsqueeze(1)
        d2 = (dxy * dxy).sum(-1)
        enemy = (alive.unsqueeze(2) & (s.owner.unsqueeze(1) !=
                                       s.owner.unsqueeze(2)))
        d2 = torch.where(enemy, d2, torch.full_like(d2, float("inf")))
        nearest_d2, nearest = d2.min(dim=2)
        need_target = (alive & (act == ATTACK) & ~built &
                       torch.isfinite(nearest_d2))
        s.target = torch.where(need_target, nearest, s.target)
        s.mission = torch.where(need_target, torch.full_like(s.mission,
                                                              ATTACK_MISSION),
                                s.mission)

        # 3) movement
        dx = s.path_x - s.x
        dy = s.path_y - s.y
        dist = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-6)
        speed = self.types.speed[typ]
        travel = torch.minimum(speed, dist)
        can_move = alive & (
            (s.mission == MOVE_MISSION) |
            (s.mission == HARVEST_MISSION) |
            (s.mission == RETURN_MISSION)
        ) & ~built
        # Local grid steering: try the straight step first, then eight
        # neighboring directions; reject blocked cells and pick the legal
        # candidate closest to the requested destination.  This is a batched
        # local clear-path primitive, not a global A* route.
        direction = torch.stack((dx / dist, dy / dist), dim=-1)
        direct = pos + direction * travel.unsqueeze(-1)
        candidates = pos.unsqueeze(2) + (
            self._move_dirs.unsqueeze(0).unsqueeze(0) *
            travel.unsqueeze(-1).unsqueeze(-1))
        candidates[:, :, 0] = direct
        map_h, map_w = s.passable.shape[1], s.passable.shape[2]
        cx = candidates[..., 0].round().long()
        cy = candidates[..., 1].round().long()
        in_bounds = ((cx >= 0) & (cx < map_w) &
                     (cy >= 0) & (cy < map_h))
        cx_safe = cx.clamp(0, map_w - 1)
        cy_safe = cy.clamp(0, map_h - 1)
        batch_ids = torch.arange(B, device=dev)
        passable = s.passable[
            batch_ids.view(B, 1, 1), cy_safe, cx_safe] & in_bounds & can_move.unsqueeze(-1)
        goal = torch.stack((s.path_x, s.path_y), dim=-1).unsqueeze(2)
        cost = ((candidates - goal) ** 2).sum(-1)
        cost = torch.where(passable, cost, torch.full_like(cost, float("inf")))
        choice = cost.argmin(dim=2)
        chosen = candidates.gather(
            2, choice.view(B, N, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
        moved = can_move & passable.any(dim=2)
        s.x = torch.where(moved, chosen[..., 0], s.x)
        s.y = torch.where(moved, chosen[..., 1], s.y)
        self._advance_global_routes(moved)
        self._resolve_economy()
        new_dx = s.dest_x - s.x
        new_dy = s.dest_y - s.y
        arrived = (moved & (s.mission == MOVE_MISSION) &
                   (torch.sqrt(new_dx * new_dx + new_dy * new_dy) <= 1e-4))
        s.mission = torch.where(arrived, torch.full_like(s.mission, IDLE),
                                s.mission)

        # 4) combat / burst timing / projectile flight
        tidx = s.target.clamp(0, N - 1)
        target_valid = ((s.target >= 0) &
                        s.alive.gather(1, tidx) &
                        (s.owner.gather(1, tidx) != s.owner))
        tgt = torch.gather(pos, 1, tidx.unsqueeze(-1).expand(-1, -1, 2))
        tgt_dist = torch.sqrt(((pos - tgt) ** 2).sum(-1)).clamp_min(0.0)
        rng = self.types.range[typ]
        min_rng = self.types.minimum_range[typ]
        s.burst_timer = (s.burst_timer - 1.0).clamp_min(0.0)
        s.proj_timer = (s.proj_timer - 1.0).clamp_min(0.0)
        burst_ready = (s.burst_left <= 0) | (s.burst_timer <= 0)
        owner_power = s.power_ratio.gather(
            1, s.owner.clamp(0, P - 1))
        powered_weapon = (
            built & (self.types.powered[typ] |
                     self.types.powered_special[typ])
        )
        power_ok = ~(powered_weapon & (owner_power < 1.0))
        cd = (s.cooldown - 1.0).clamp_min(0.0)
        shoot = (alive & ~built & (s.mission == ATTACK_MISSION) &
                 target_valid & (tgt_dist <= rng) & (tgt_dist >= min_rng) &
                 (cd <= 0.0) & burst_ready & ~s.proj_alive & power_ok)
        burst_count = self.types.burst[typ].clamp_min(1.0).long()
        initial = shoot & (s.burst_left <= 0)
        continuation = shoot & (s.burst_left > 0)
        next_left = torch.where(
            initial, burst_count - 1,
            torch.where(continuation, s.burst_left - 1, s.burst_left))
        s.burst_left = torch.where(shoot, next_left, s.burst_left)
        burst_n = self.types.burst[typ].clamp_min(1.0).long()
        s.burst_index = torch.where(
            shoot, (s.burst_index + 1) % burst_n, s.burst_index)
        s.burst_timer = torch.where(
            shoot & (next_left > 0), torch.ones_like(s.burst_timer),
            torch.where(shoot, torch.zeros_like(s.burst_timer),
                        s.burst_timer))
        s.cooldown = torch.where(
            shoot & (next_left <= 0), self.types.cooldown[typ],
            torch.where(shoot, torch.zeros_like(s.cooldown), s.cooldown))

        # One in-flight projectile slot per shooter.  Speed is in the same
        # leptons/frame convention as rules Speed; one Tensor Core step is
        # TICKS_PER_STEP logical frames.
        speed_cells = self.types.weapon_speed[typ] / 256.0 * TICKS_PER_STEP
        flight = torch.where(
            speed_cells > 0,
            tgt_dist / speed_cells.clamp_min(1e-6),
            torch.zeros_like(tgt_dist))
        s.proj_alive = torch.where(shoot, torch.ones_like(s.proj_alive),
                                   s.proj_alive)
        s.proj_owner = torch.where(shoot, s.owner, s.proj_owner)
        s.proj_type = torch.where(shoot, typ, s.proj_type)
        s.proj_target = torch.where(shoot, tidx, s.proj_target)
        s.proj_timer = torch.where(shoot, flight, s.proj_timer)
        s.proj_x = torch.where(shoot, s.x, s.proj_x)
        s.proj_y = torch.where(shoot, s.y, s.proj_y)

        # Resolve impacts.  Splash uses the original warhead CellSpread and
        # PercentAtMax linear falloff; the primary target always gets full
        # damage.  Damage is truncated to an integer and positive hits have a
        # minimum of one point.
        ready = s.proj_alive & (s.proj_timer <= 0.0)
        if bool(ready.any()):
            ptype = s.proj_type.clamp(0, self.types.n_types - 1)
            ptarget = s.proj_target.clamp(0, N - 1)
            powner = s.proj_owner
            target_alive = s.alive.gather(1, ptarget)
            target_owner = s.owner.gather(1, ptarget)
            impact = torch.gather(
                pos, 1, ptarget.unsqueeze(-1).expand(-1, -1, 2))
            impact_dist = torch.sqrt(
                ((impact.unsqueeze(2) - pos.unsqueeze(1)) ** 2).sum(-1))
            victim_type = s.type_id.clamp(0, self.types.n_types - 1)
            victim_armor = self.types.armor_id[victim_type]
            verses = self.types.verses[
                ptype.unsqueeze(2), victim_armor.unsqueeze(1)]
            spread = self.types.cell_spread[ptype].unsqueeze(2)
            p_at_max = self.types.percent_at_max[ptype].unsqueeze(2)
            direct = (torch.arange(N, device=dev).view(1, 1, N) ==
                      ptarget.unsqueeze(2))
            falloff = torch.where(
                spread > 0,
                1.0 - (1.0 - p_at_max) *
                (impact_dist / spread.clamp_min(1e-6)).clamp(0.0, 1.0),
                torch.ones_like(impact_dist))
            falloff = torch.where(direct, torch.ones_like(falloff), falloff)
            in_area = direct | ((spread > 0) & (impact_dist <= spread))
            victim_alive = s.alive.unsqueeze(1)
            can_hit = victim_alive & (
                (s.owner.unsqueeze(1) != powner.unsqueeze(2)) |
                self.types.affects_allies[ptype].unsqueeze(2))
            valid_impact = (ready & target_alive &
                            (target_owner != powner))
            hitmask = valid_impact.unsqueeze(2) & in_area & can_hit
            base = self.types.damage[ptype].unsqueeze(2)
            raw = base * verses * falloff
            rounded = torch.where(
                raw > 0, torch.floor(raw).clamp_min(1.0),
                torch.zeros_like(raw))
            total = (rounded * hitmask.float()).sum(dim=1)
            s.hp = s.hp - total
            s.proj_alive = s.proj_alive & ~ready
            s.proj_owner = torch.where(
                ready, torch.full_like(s.proj_owner, -1), s.proj_owner)
            s.proj_type = torch.where(
                ready, torch.full_like(s.proj_type, -1), s.proj_type)
            s.proj_target = torch.where(
                ready, torch.full_like(s.proj_target, -1), s.proj_target)
            s.proj_timer = torch.where(
                ready, torch.zeros_like(s.proj_timer), s.proj_timer)

        dead = alive & (s.hp <= 0)
        s.alive = alive & ~dead
        s.target = torch.where(dead, torch.full_like(s.target, -1), s.target)
        s.mission = torch.where(dead, torch.full_like(s.mission, IDLE), s.mission)
        s.burst_left = torch.where(
            dead, torch.zeros_like(s.burst_left), s.burst_left)
        s.burst_index = torch.where(
            dead, torch.zeros_like(s.burst_index), s.burst_index)

        # 5) economy + production
        self._recompute_power()
        s.money = (s.money + s.income).clamp_max(1e6)
        bt = build_type.clamp(-1, self.types.n_types - 1)
        bt_safe = bt.clamp_min(0)
        unlocked = self.tech_unlocked(s)
        tech_ok = unlocked.gather(
            2, bt_safe.unsqueeze(-1)).squeeze(-1)
        valid_bt = (build_type >= 0) & (build_type < self.types.n_types)
        # A type that explicitly names a factory (e.g. InfantryType or
        # UnitType) requires a living owned building with the same Factory=.
        # Building types have no required factory and remain gated by tech.
        entity_factory = self.types.factory_ids[typ]
        required_factory = self.types.factory_ids[bt_safe]
        players = torch.arange(P, device=dev).view(1, P, 1)
        factory_match = (
            (entity_factory.unsqueeze(1) == required_factory.unsqueeze(2)) &
            (s.owner.unsqueeze(1) == players) &
            s.alive.unsqueeze(1) &
            self.types.is_building[typ].unsqueeze(1)
        ).any(dim=2)
        factory_ok = (required_factory == 0) | factory_match
        can_start = valid_bt & (s.prod_type < 0) & \
            (s.money >= self.types.cost[bt_safe]) & tech_ok & factory_ok
        s.money = torch.where(can_start,
                              s.money - self.types.cost[bt_safe],
                              s.money)
        s.prod_type = torch.where(can_start, build_type, s.prod_type)
        s.prod_timer = torch.where(
            can_start, self.types.build_time[bt_safe], s.prod_timer)
        prod_speed = self.production_speed()
        s.prod_timer = torch.where(s.prod_type >= 0,
                                   s.prod_timer - prod_speed,
                                   s.prod_timer)
        ready = (s.prod_type >= 0) & (s.prod_timer <= 0)
        if bool(ready.any()):
            slots = self._free_slots()
            valid_slot = ready & (slots >= 0)
            if bool(valid_slot.any()):
                pidx = torch.arange(P, device=dev).unsqueeze(0).expand(B, -1)
                batch = torch.arange(B, device=dev).unsqueeze(1).expand(-1, P)
                flat_slot = (batch * N + slots).reshape(-1)
                flat_ok = valid_slot.reshape(-1)
                flat_idx = flat_slot[flat_ok]
                new_type = s.prod_type.reshape(-1)[flat_ok]
                new_owner = pidx.reshape(-1)[flat_ok]
                bx = self._base[new_owner, 0]
                by = self._base[new_owner, 1]
                is_new_building = self.types.is_building[new_type]
                if build_x is not None and build_y is not None:
                    px = build_x.reshape(-1)[flat_ok].float().clamp(
                        0, self.cfg.map_width - 1)
                    py = build_y.reshape(-1)[flat_ok].float().clamp(
                        0, self.cfg.map_height - 1)
                    ix = px.round().long()
                    iy = py.round().long()
                    can_place = self.state.passable[
                        batch.reshape(-1)[flat_ok], iy, ix]
                    bx = torch.where(is_new_building & can_place, px, bx)
                    by = torch.where(is_new_building & can_place, py, by)
                s.type_id.reshape(-1).index_put_((flat_idx,), new_type)
                s.owner.reshape(-1).index_put_((flat_idx,), new_owner)
                s.hp.reshape(-1).index_put_(
                    (flat_idx,), self.types.max_hp[new_type])
                s.max_hp.reshape(-1).index_put_(
                    (flat_idx,), self.types.max_hp[new_type])
                s.x.reshape(-1).index_put_(
                    (flat_idx,), bx + (new_type == self._tank_id).float())
                s.y.reshape(-1).index_put_(
                    (flat_idx,), by - (new_type == self._tank_id).float())
                s.alive.reshape(-1).index_put_(
                    (flat_idx,), torch.ones_like(new_type, dtype=torch.bool))
                s.mission.reshape(-1).index_put_(
                    (flat_idx,), torch.zeros_like(new_type))
                s.target.reshape(-1).index_put_(
                    (flat_idx,), torch.full_like(new_type, -1))
                s.cooldown.reshape(-1).index_put_(
                    (flat_idx,), torch.zeros_like(new_type, dtype=torch.float32))
                s.burst_left.reshape(-1).index_put_(
                    (flat_idx,), torch.zeros_like(new_type))
                s.burst_timer.reshape(-1).index_put_(
                    (flat_idx,), torch.zeros_like(new_type,
                                                 dtype=torch.float32))
                s.proj_alive.reshape(-1).index_put_(
                    (flat_idx,), torch.zeros_like(new_type, dtype=torch.bool))
                s.prod_type = torch.where(valid_slot,
                                          torch.full_like(s.prod_type, -1),
                                          s.prod_type)
                s.prod_timer = torch.where(valid_slot,
                                           torch.zeros_like(s.prod_timer),
                                           s.prod_timer)
        self._recompute_power()

        # 6) terminal state
        s.step += 1
        oh = F.one_hot(s.owner.clamp_min(0), P).float()
        alive_by_player = (oh * s.alive.float().unsqueeze(-1)).amax(dim=1) > 0
        team_alive = torch.zeros(B, 2, device=dev)
        team_alive.scatter_add_(1, s.player_team, alive_by_player.float())
        team_alive = team_alive > 0
        n_alive = team_alive.sum(dim=1)
        s.done = s.done | (n_alive <= 1) | (s.step >= self.cfg.max_steps)
        one = n_alive == 1
        s.winner = torch.where(
            one, team_alive.float().argmax(dim=1),
            torch.full_like(s.winner, -1))
        return s

    # ------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------
    def observe(self):
        self._recompute_power()
        c = self.cfg
        s = self.state
        B, N, P = c.batch_size, c.max_entities, c.players
        H = W = c.grid
        dev = self.device
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        built = self.types.is_building[typ]
        team = s.player_team.gather(1, s.owner.clamp_min(0).reshape(B, N))
        sx = W / max(1, c.map_width)
        sy = H / max(1, c.map_height)
        bx = (s.x * sx).long().clamp(0, W - 1)
        by = (s.y * sy).long().clamp(0, H - 1)
        spatial = by * W + bx
        channel_base = (torch.arange(B, device=dev).unsqueeze(1) * 9) * (H * W)
        grid = torch.zeros((B, 9, H * W), dtype=torch.float32, device=dev)
        grid_flat = grid.reshape(-1)
        weight = s.alive.float()

        def add(channel: int, mask: torch.Tensor, value: torch.Tensor) -> None:
            target = channel_base + channel * (H * W) + spatial
            grid_flat.index_add_(
                0, target.reshape(-1)[mask.reshape(-1)],
                value.reshape(-1)[mask.reshape(-1)])

        mask_my_u = s.alive & (team == 0) & ~built
        mask_en_u = s.alive & (team == 1) & ~built
        mask_my_b = s.alive & (team == 0) & built
        mask_en_b = s.alive & (team == 1) & built
        add(0, mask_my_u, weight)
        add(1, mask_en_u, weight)
        add(2, mask_my_b, weight)
        add(3, mask_en_b, weight)
        add(4, mask_my_u, (s.hp / s.max_hp.clamp_min(1.0)).clamp(0, 1))
        add(5, mask_en_u, (s.hp / s.max_hp.clamp_min(1.0)).clamp(0, 1))
        add(6, mask_my_u, self.types.value[typ] / 50.0)
        add(7, mask_en_u, self.types.value[typ] / 50.0)
        ore_view = F.interpolate(
            s.ore.unsqueeze(1), size=(H, W), mode="nearest"
        ).squeeze(1)
        grid[:, 8] = ore_view.reshape(B, -1).clamp(0.0, 1.0)
        grid[:, 0:8] = grid[:, 0:8].clamp_max(5.0) / 5.0
        grid = grid.reshape(B, 9, H, W)
        my_u = mask_my_u.sum(1).float()
        en_u = mask_en_u.sum(1).float()
        my_b = mask_my_b.sum(1).float()
        en_b = mask_en_b.sum(1).float()
        typ = s.type_id.clamp(0, self.types.n_types - 1)
        storage = self.types.storage[typ].clamp_min(1.0)
        harvester = self.types.harvester[typ] & s.alive
        refinery = self.types.refinery[typ] & s.alive
        cargo_fraction = (s.cargo / storage).clamp(0.0, 1.0)
        cargo_mean = (
            (cargo_fraction * harvester.float()).sum(1) /
            harvester.float().sum(1).clamp_min(1.0)
        )
        useful = s.alive & ~built
        ammo_mean = (
            (s.ammo.clamp(0.0, 255.0) * useful.float()).sum(1) /
            useful.float().sum(1).clamp_min(1.0)
        )
        reload_mean = (
            (s.cooldown.clamp(0.0, 255.0) * useful.float()).sum(1) /
            useful.float().sum(1).clamp_min(1.0)
        )
        glob = torch.stack((
            s.money[:, 0] / 10000.0,
            s.income[:, 0] / 100.0,
            my_u / 50.0,
            en_u / 50.0,
            my_b / 30.0,
            en_b / 30.0,
            s.step.float() / max(1, c.max_steps),
            s.done.float(),
            s.winner.float() / 2.0,
            (my_u + 1.0) / (en_u + 1.0) / 10.0,
            s.power_ratio[:, 0].clamp(0.0, 1.0),
            s.power_ratio[:, 1].clamp(0.0, 1.0),
            cargo_mean,
            harvester.sum(1).float() / 20.0,
            refinery.sum(1).float() / 10.0,
            (s.prod_type[:, 0] >= 0).float(),
            s.prod_timer[:, 0].clamp(0.0, 54.0) / 54.0,
            ammo_mean / 64.0,
            reload_mean / 255.0,
        ), dim=1)
        return grid, glob

