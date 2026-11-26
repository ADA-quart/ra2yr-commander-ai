# 阶段 3 前置调查：游戏本体 与 LuaAPI 项目

日期：2026-09-17　调查者：Codex

---

## 一、游戏本体（本机这一份）

### 二进制指纹

| 项 | 值 |
| --- | --- |
| 文件 | `gamemd.exe`，4,813,072 字节 |
| SHA256 | `7B8A068535D6AF06845EDF95AE829B113D00C02909330E16F197426CD7DB94B6` |
| PE 机器码 | `0x014C`（x86） |
| **PE 时间戳** | **`0x3BDF544E` = 2001-10-31 01:30:54 UTC** |
| ImageBase | `0x00400000` |
| 节区数 | 4 |
| 版本资源 | 1.11 |

**结论：这就是 vera20k 逆向报告里的那份 retail 构建。**
报告里记录的 PE 指纹 `0x3BDF544E / imagebase 0x00400000` 与本机文件**完全一致**；
我们另外还实测验证了两处：帧计数器 `g_CurrentFrameCounter @ 0x00A8ED84` 的
`mov/inc/mov` 指令序列，以及 `DAT_00a8eb60` 的 speed byte 取值 —— 全部对得上。
所以第三方给的那些地址、偏移、结构体布局，对本机**直接适用**。
LuaAPI 标注目标为 "Yuri's Revenge v1.001"，与本机构建同源。

### 改动情况

- **没有** Ares / Phobos 等框架（目录中无相关 DLL / mix）。`gamemd.exe` 是原版二进制。
- 三个较新的数据文件（相对基础文件 14:51~14:52 的打包时间）：
  - `expandmd01.mix`（4.6 MB，**09-05 19:12**）：打包者的"规则修复"（苏系防空、幻影/乌贼/超时空兵等）。
   引擎按 `EXPANDMD%02d.MIX` 规则加载，**这份会被读取**。
  - `_localmd.mix`（4.8 MB，09-05 17:52）：文件名带下划线前缀。gamemd.exe 里出现的加载名是
    `LOCAL.MIX / LOCALMD.MIX / CACHE.MIX / CACHEMD.MIX`，**没有带下划线的版本** ——
    这份文件很可能根本没被引擎加载（待确认，但对联机兼容性判断很重要）。
  - `thememd.mix` / `movmd03.mix` 只有 5 字节（占位/空文件）。
- 我们额外装的两个兼容层：`ddraw.dll`（DDrawCompat 图形）、
  `wsock32.dll`+`ipxwrapper.dll`+`mswsock.dll`+`dpwsockx.dll`（IPXWrapper 联机）。

---

## 二、LuaAPI 项目（WolfCTOS/LuaAPI-for-Red-Alert-2）

### 它是什么

把 Lua 5.4 运行时注入 `gamemd.exe`，用 Lua 脚本读写游戏状态。
C++ 层**基于 CnCNet 的 YRpp**，依赖 Lua、MinHook、sol2、spdlog（全部以 vendored 源码形式提供，
通过 git submodule 拉取）。构建目标：`LuaAPI.dll`（x86，静态 CRT `/MT`）+ `injector.exe`。

### 项目健康度

| 指标 | 值 |
| --- | --- |
| 建仓 | 2026-08-09（约 5 周） |
| 最近推送 | 2026-09-13 |
| Star / Fork | 0 ~ 1 / 0 |
| 发布 | v1.0.0（08-26）、v0.1.0-alpha（08-25） |
| Open issues | 16，**全部由作者本人开**（当作个人路线图看板用，不是用户反馈） |
| License | README 写 MIT，但**仓库里没有 LICENSE 文件**，GitHub 识别不到许可证 |
| 开发方式 | 仓库含 `AGENTS.md`；issue 全是 "M14.1 Runtime Boundary / Gate 3 DoD / BLOCKED" 式文档 —— 典型 AI agent 驱动开发 |

### 🔴 决定性发现：发布包缺少核心文件

- `injector.exe` 的宽字符串里明确写着要注入 `\LuaAPI.dll`，并且有
  `Injection failed` / `Injected into freshly spawned gamemd.exe` 等提示。
- 但 **v1.0.0 和 v0.1.0-alpha 两个 zip 里都没有 `LuaAPI.dll`**（逐文件核对过）。
- `injector.exe` 内嵌 PE 检测结果：**0 个**（不是把 DLL 藏在自己里面）。

→ **开箱即用不成立。** 要用它必须自己从源码编译，而编译需要：
**MSVC（C++20 + 静态 CRT）+ CMake + git submodules**。
本机现状：CMake 有、git 有、**MSVC 没有**（无 cl.exe / MSBuild / vswhere），
gcc / clang 也没有。

### 它的 API 面（从发布包里的示例脚本反推，均为实际用到的调用）

| 类别 | 已见调用 |
| --- | --- |
| 玩家 | `House.GetPlayer()` / `GetByIndex` / `GetCount` / `IsHuman` / `IsAlliedWith` / `GetName` / `GetCredits` / `AddCredits` / `SpawnUnit` |
| 世界 | `World.GetUnits()` / `GetBuildings()` / `GetUnitsInRadius()` |
| 单位 | `IsAlive` / `GetKind` / `GetOwner` / `GetHealth` / `GetMaxHealth` / `GetPosition` / `GetDistanceTo` / `IsIdle` |
| **指令** | **`unit:MoveTo(x,y)`、`unit:Hunt()`**（tesla_overload 里还有攻击类调用） |
| 引擎 | `Engine.PrintMessage()` |
| 事件 | `Update(frame)`（逻辑帧）、`OnScenarioStart`、`OnUnitDestroyed`、`OnPreDamage` |

### 它自己的 AI 进展（重点）

- M14 系列（AI 决策）issue 状态：**BLOCKED / "DO NOT IMPLEMENT YET"**，
  其中 #7 明说 UnitController 模块不可用，#8 说"当前 AI-vs-AI 观战测试还不可用"。
- **#13 标题就是 "Smart AI — AI-vs-AI Spectator Test"：调查为什么 AI 对 AI 观战不工作** ——
  正是我们最想要的自对弈形态，而它**还没跑通**。
- 随包发布的 `smart_ai` 示例本质：每 30 帧扫描一次，发现 AI 方建筑掉血就把附近闲置坦克
  `MoveTo` 过去并 `Hunt()`，再打印一条消息 —— 是给原版 AI 打的战术补丁，不是能独立作战的 AI。

---

## 三、对方案的修正

1. **"LuaAPI 无前置条件"是错的**：它需要和 YRpp 一样的 MSVC 工具链。
2. **但它和 YRpp 不是二选一**：LuaAPI 本身就是 YRpp 的 Lua 封装层。
   合理路径是：装一次 MSVC → 先编译 LuaAPI 拿到脚本级迭代速度 → 缺什么再往 YRpp 下沉写 C++。
3. **零工具链的兜底仍然有效**：我们已有的 Python 外部内存读写（ReadProcessMemory）
   不需要编译任何东西，能做**状态采集**（模仿学习的数据源），只是下不了指令。
4. **自对弈的前提要重新评估**：LuaAPI 的 AI-vs-AI 观战模式尚未跑通，
   我们的 12 实例并行自对弈方案需要自己解决"如何无头开一局并对战到底"。

## 四、待确认项

- `_localmd.mix` 到底有没有被引擎加载（决定联机双方需要哪些文件一致）。
- LuaAPI 从源码能否在本机一次编译通过（需要先装 MSVC Build Tools）。
- 注入器与 DDrawCompat、IPXWrapper 两个钩子共存是否稳定（必须实测）。
- LuaAPI 宣称的 "CnCNet lockstep determinism / 零 OOS" 无第三方验证。

---

## 五、"游戏能否在后台继续跑"的实测结论（2026-09-17 晚）

### 实测数据（`watch_window.py` 每 2 秒采样：窗口状态 + 逻辑帧号）

| 窗口状态 | 采样数 | 帧号增量 |
| --- | ---: | ---: |
| 未最小化 + 前台 | 91 | +25620（平均 281/采样） |
| 未最小化 + **非前台** | 2 | +1980（平均 990/采样，仅在失焦后的过渡窗口出现） |
| 最小化 + 非前台 | 155 | +570（平均 3.7，等于冻结） |

空场自由跑的前台峰值：**400~840 帧/秒**（2 秒采样）。

### 结论

1. **失焦会让引擎"暂停模拟 + 自我最小化"，两件事发生在同一段逻辑里。**
   我们拦截了 `ShowWindow(SW_MINIMIZE)`（IAT 钩子）并吞掉了窗口的
   `WM_ACTIVATE(WA_INACTIVE)` / `WM_ACTIVATEAPP(FALSE)` / `WM_KILLFOCUS`，
   **最小化确实被拦住了，但暂停照常发生**（帧号在拦截发生的同一秒冻结），
   甚至出现"切回前台也不恢复"的更糟状态。
   → 单纯在窗口层做文章解决不了，必须改引擎内部那段"失焦处理"逻辑。

2. **推荐路线：改用局域网对战模式。** 多人游戏为维持 lockstep 不会因单个客户端失焦而暂停，
   而且这正是本项目的最终形态。代价是网络模式下节拍由协商帧率决定
   （默认 divisor 30 → 2 个 16ms 桶 ≈ 31 帧/秒），比单机自由跑慢，但可无人值守。

3. **可选路线：继续逆向。** 抓手是现成的——我们拦到过引擎内部发起的
   `ShowWindow(hwnd, cmd=7)`。记录该调用的返回地址即可定位 gamemd.exe 里那段函数，
   进而找到它设置的暂停标志并绕过。收益是保留单机 400+ 帧/秒的自由跑速度（对自对弈农场很有价值）。

### 相关工具（均已可用）

| 工具 | 作用 |
| --- | --- |
| `injector/inject.exe` | 命令行注入器（--pid / --name / --launch） |
| `nominimize/nominimize.cpp` → `ra2_keepalive.dll` | 窗口消息过滤 + IAT 钩子 + 看门狗（本次实验版，结论是不足以解除暂停） |
| `watch_window.py` | 窗口状态与帧号采样器 |

### ✅ 最终解决方案：换成 cnc-ddraw 的窗口模式（2026-09-17 21:00 验证）

**结论：全屏（含无边框）下引擎会走"表面丢失 → 暂停"路径；改成真窗口后失焦不再暂停。**

用的是社区现成方案 **[cnc-ddraw](https://github.com/FunkyFr3sh/cnc-ddraw)**（FunkyFr3sh，
CnCNet 给红警/尤里复仇官方使用的 DirectDraw 包装器，README 明确写支持修复 "defective Alt+Tab"）。

实测对比（`watch_window.py` 采样，逻辑帧号增量）：

| 显示模式 | 非前台时的帧号增量 |
| --- | --- |
| DDrawCompat borderless（全屏） | ≈0（冻结） |
| **cnc-ddraw windowed=true** | **+1146/采样 ≈ 573 帧/秒** |

部署方式（AI 副本 `game_ai1`）：

1. 下载 https://github.com/FunkyFr3sh/cnc-ddraw/releases/latest/download/cnc-ddraw.zip
2. 解压进游戏目录（得到 `ddraw.dll` / `ddraw.ini` / `cnc-ddraw config.exe`）；
   **注意它和 DDrawCompat 都是 ddraw.dll，必须二选一**（原 DDrawCompat 已备份到 `game_ai1/Backup/ddraw.dll.ddrawcompat`）
3. `ddraw.ini` 关键项：`windowed=true`、`border=true`（带标题栏）、`maintas=true`
4. 效果：800×600 客户区 → 816×639 的真窗口，居中，可移动/缩放，Alt+Enter 切全屏，
   自动记忆窗口位置；**失焦不再暂停，也不再自我最小化**

对自对弈农场的意义：每个实例一个小窗口即可后台常驻，不受焦点影响——比改引擎安全得多。
