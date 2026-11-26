# 阵营 / 国家 / 特殊兵种

> 数据来源：ModEnc `[Countries]`（引擎硬编码顺序）+ CnCmaps / C&C Wiki 的国家专有单位。
> 内部名是游戏运行时 `HouseClass.faction` 返回的字符串，**写代码时用它**。

---

## 1. 国家索引（`rules(md).ini [Countries]`，顺序不可改）

| # | 内部名 | 国家 | 阵营 | 专有单位 |
|---|---|---|---|---|
| 0 | `Americans` | 美国 | 盟军 | **伞兵**（Paratroopers，技能型） |
| 1 | `Alliance` | 韩国 | 盟军 | **黑鹰战机**（Black Eagle） |
| 2 | `French` | 法国 | 盟军 | **巨炮**（Grand Cannon，防御建筑） |
| 3 | `Germans` | 德国 | 盟军 | **坦克杀手**（Tank Destroyer） |
| 4 | `British` | 英国 | 盟军 | **狙击手**（Sniper） |
| 5 | `Africans` | 利比亚 | 苏联 | **自爆卡车**（Demolition Truck） |
| 6 | `Arabs` | 伊拉克 | 苏联 | **辐射工兵**（Desolator） |
| 7 | `Confederation` | 古巴 | 苏联 | **恐怖分子**（Terrorist） |
| 8 | `Russians` | 俄罗斯 | 苏联 | **磁能坦克**（Tesla Tank） |
| 9 | `YuriCountry` | 尤里 | 尤里 | **尤里 X / 尤里改** |

> ⚠️ **注意** `Alliance` 不是"盟军阵营"，而是**韩国**这个国家。
> 盟军阵营包含 Americans / Alliance / French / Germans / British 五个国家。
> 我们之前 `Side=1` 实际选中的就是韩国。

---

## 2. AI 怎么处理"国家差异"

### 2.1 动作空间保持语义化（不随国家变）

```
TRAIN_INFANTRY   步兵
TRAIN_VEHICLE    车辆
TRAIN_AIRCRAFT   飞机
TRAIN_SPECIAL    特殊兵种   <- 具体单位由国家查表决定
```

**查表**（`ra2_types.COUNTRY_UNITS`）：

| 动作 | 韩国 | 伊拉克 | 俄罗斯 | 英国 | ... |
|---|---|---|---|---|---|
| TRAIN_SPECIAL | 黑鹰战机 | 辐射工兵 | 磁能坦克 | 狙击手 | ... |

**好处**：
- 动作空间恒定（PPO 网络结构不变）
- 网络通过 **国家 one-hot 观测** 学会"我在哪国该造什么"
- 换国家不用换模型（AlphaStar 的"种族条件策略"做法）

### 2.2 观测里加国家/阵营编码（Phase 2）

`global` 向量追加：
```
[is_ally, is_soviet, is_yuri]          # 阵营 3 维
[is_america, is_korea, ..., is_yuri]   # 国家 10 维（可选，更细）
```

### 2.3 掩码（Action Masking）负责"能不能造"

- 科技等级不够 / 前置建筑缺失 / 钱不够 → **对应动作 mask 掉**
- 特殊单位为空格子时（比如某些国家没有特殊车辆）→ 该动作永远 mask

---

## 3. 三阵营的核心差异（训练时的关键先验）

| | 盟军 | 苏联 | 尤里 |
|---|---|---|---|
| 经济 | 矿场便宜、有修理厂 | 有工业工厂（省钱） | 生化反应堆（发电+兵） |
| 电力 | 电厂（800） | 磁暴线圈反应堆（600） | 生化反应堆 |
| 步兵 | 大兵（可部署成沙包） | 动员兵（便宜量大） | 狂兽人 / 尤里信徒 |
| 车辆 | 灰熊（快） | 犀牛（硬） | 狂风坦克 |
| 空军 | 黑鹰/入侵者 | 基洛夫飞艇 | UFO |
| 特色 | 光棱塔、超时空 | 磁暴、铁幕 | 精神控制、磁电 |
| 超级武器 | 天气控制器 | 核弹 | 心灵控制器 |

**对训练的意义**：同一张地图、同样的开局资金，**三个阵营的最优建造顺序不同**——
这正是我们要让网络学出来的东西（而不是写死三条规则）。

---

## 4. 后续（Phase 2 之后）

1. **随机国家训练**：每局开始时在 spawn.ini 里随机 `Side=0..9`，把国家 one-hot 喂给网络
2. **对手国家也进观测**（学会针对性打法：见伊拉克就防辐射工兵）
3. **评估**：同一模型在 10 个国家上的胜率表

---

## 5. 参考

- ModEnc `[Countries]`：<https://modenc.renegadeprojects.com/Countries>
- CnCmaps 阵营与特殊单位：<https://cncmaps.com/>（Factions of Red Alert 2）
