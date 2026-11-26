# RA2 工作区交接

完整交接文档：

`C:\Projects\hsjj\ai\docs\HANDOFF-2026-10-20.md`

最高优先级：

1. 先读 `C:\Projects\hsjj\AGENTS.md`。
2. 当前不要启动游戏或长训练；交接时所有进程已停止。
3. 稳定 v1 诊断基线：`ai\runs\commander_bc_f0_dagger1_v2.pt`
4. v2 最新 smoke：`ai\runs\commander_bc_v2_scenarios_ctx_v3.pt`
5. 路线：`ai\docs\route-2026.md`（rev4）；状态：`ai\STATUS.md` §13.10。
6. 下一步是 v2 scenario 数据扩量 / 第二轮 DAgger，不是直接 PPO。
7. 查"原版规则/官方设计意图"先看 `ai\docs\westwood-dev-notes.md`：西木补丁原文已存
   `ai\docs\raw\`，`rulesmd.ini` 行尾的开发者注释（91 行改值史 + 144 个 `AI*` 键）才是现存
   最接近开发日志的东西；**C&C Wiki / TCRF 的补丁数值与我们的 `rulesmd.ini` 对不上，不要引用**。

## 工作区文件夹

- `C:\Projects\hsjj\ai`：训练、Native bridge、实例、数据、文档
- `C:\Projects\hsjj\game`：人类正常游玩原版副本

`ai` 下主要目录：`env`、`instances`、`game_ai1`、`runs`、`docs`、
`data`、`openra`、`vendor`、`injector`、`probe_dll`、`logs`、`models`、
`train`、`gpu_sim` 等；详细说明见完整交接文档。
