# When2Speak / DIAL-Collab 原始实验数据全量审计与实验叙事重构指南

> **文档性质**：独立审计与构思文档（**未对 `paper/` 下任何已有论文文件或图表做任何修改**）。  
> **数据原则**：严格提取自项目内全部已运行 notebook（[`notebooks/00`](../notebooks/00_setup_and_preflight.ipynb)–[`12`](../notebooks/12_pagemantle_hard_v3_ablations_and_dbcse.ipynb)）的**原始输出日志**，**不做修饰、不藏负向结果、不套用论文后处理重命名（如“方案 A”）**。  
> **图片原则**：全部图片均为项目**已有图表**的原样呈现（5 张由 `paper/figures/*.pdf` 原样转存 PNG 以便 Markdown 预览，2 张直接提取自 `NB08` / `NB09` notebook 单元格输出，未重绘或篡改任何像素）。  
> **用途**：帮助你在不被现有草稿叙事绑架的前提下，看清全部实验资产的真实底牌，判断哪些结果扎实、哪些存在硬伤、哪些放正文/附录/剔除，从而重新构思实验部分的逻辑与整体叙事。

---

## 目录

1. [项目全量实验总览与原始数据卫生审计](#1-项目全量实验总览与原始数据卫生审计)
2. [核心主批次原始数据（GPT-5 统一双裁判套件：NB10 / NB11 / NB12）](#2-核心主批次原始数据gpt-5-统一双裁判套件nb10--nb11--nb12)
3. [早期/历史批次原始数据（GPT-4.1 套件与完整 7 维消融：NB00–NB09）](#3-早期历史批次原始数据gpt-41-套件与完整-7-维消融nb00nb09)
4. [现存全部 7 张图片资产清点与质量诊断](#4-现存全部-7-张图片资产清点与质量诊断)
5. [不加修饰的结果诊断：哪些是“好的”，哪些是“不好的”？](#5-不加修饰的结果诊断哪些是好的哪些是不好的)
6. [正文 vs. 补充材料 vs. 剔除的判定依据与逐项归属清单](#6-正文-vs-补充材料-vs-剔除的判定依据与逐项归属清单)
7. [实验部分思路与整体叙述重构方案（3 套可选路线）](#7-实验部分思路与整体叙述重构方案3-套可选路线)

---

## 1. 项目全量实验总览与原始数据卫生审计

### 1.1 全部 13 个 Notebook 实验资产清单

项目实验跨越**两个明显不同的批次时代**：
- **早期批次（Era I，NB00–NB09，2026-11-20 至 11-24）**：以 `gpt-4.1-mini`（Luna）和 `gpt-4.1`（Terra）为核心骨干，裁判为 `gpt-4.1`（部分配 `DeepSeek-V4.1-Flash`），包含完整的 7 维消融（A1–A7）、PageMantle-Ext、初代 Official-8 与初代 PageMantle-Hard。
- **核心主批次（Era II，NB10–NB12，2026-12-02 至 12-04）**：为回应早期审稿意见（`paper_review_report.md`）而重做的 GPT-5 系列实验，骨干为 `gpt-5.4-mini`、`gpt-5.4`、`gpt-5.6-terra`，裁判统一为跨家族双裁判 `gpt-5.4 + DeepSeek-V4.1-Flash`，所有时机基线统一用相同 200 轮验证集校准，并加入 Prompt-Matched Direct、Holm–Bonferroni 检验等规范流程。

| Notebook | 阶段 | 评测基准与样本量 | 骨干模型 | 裁判模型 | 是否有原始输出/图片 | 原始状态与关键注记 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| [NB00](../notebooks/00_setup_and_preflight.ipynb) | Setup | When2Speak 切分核验 (`200/400/2000`) | `gpt-4.1-mini/4.1`, `jev-latest` | — | 有输出 / 0 图 | 确认 30 项单测通过；数据集缓存就绪 |
| [NB01](../notebooks/01_build_pagemantle_ext.ipynb) | Build | PageMantle-Ext (`64` 任务: `8+24+32`) | `gpt-4.1` 润色与歧义审核 | — | 有输出 / 0 图 | 0 记录重叠，DB 100% 通过，无歧义率 94.64%（**注：含模板循环性问题**） |
| [NB02](../notebooks/02_pilot_verification.ipynb) | Era I Pilot | W2S-Pilot (`400`) + PM-Ext Pilot (`16`) + W1 Stream (`8`) | `gpt-4.1-mini` | `gpt-4.1` | 有输出 / 0 图 | **自动评分卡判定 `NO_GO` (3/5)**；首次暴露 `-skep` AUROC > `margin` |
| [NB03](../notebooks/03_exp_when2speak_main.ipynb) | Era I Main | W2S-Main (`2,000`) | `gpt-4.1-mini`, `gpt-4.1`, `jev-latest` | — | 有输出 / 0 图 | **仅 DIAL 校准**，B1/B2 未校准；后来被 NB10 降级为历史只读对照 |
| [NB04](../notebooks/04_exp_pagemantle_and_online_dbcse.ipynb) | Era I Main | PM-Ext Held-out (`40`) + Stream (`24`) | `gpt-4.1-mini`, `gpt-4.1` | `gpt-4.1` | 有输出 / 0 图 | 模板化基准，SilAcc 普遍 1.00；DB-CSE 进化后反降 `-0.02` |
| [NB05](../notebooks/05_exp_ablations_and_scaling.ipynb) | Era I Abl. | W2S (`1,000`) + PM-Ext (`32`) + λ-Pareto (`2,000`) | `gpt-4.1-mini` | `gpt-4.1` | 有输出 / 0 图 | **唯一完整的 A1–A7 消融矩阵**；A4 Skeptic-Only、A3、A6 均推翻原设计预期 |
| [NB06](../notebooks/06_analysis_and_paper_artifacts.ipynb) | Era I Export | 汇总 NB03–05 生成表格/图/30条人工抽检表 | — | — | 有输出 / 0 图 | 导出 `human_calibration_30.csv`（**至今未填写人工标注**） |
| [NB07](../notebooks/07_cross_model_generalization.ipynb) | Era I Cross | W2S-Pilot (`400`) + PM-Ext (`24`) | 6 模型 (`4o`, `5.6-luna/terra/sol`, `DeepSeek`, `GLM`) | `gpt-4.1` + `DeepSeek` | 有输出 / 0 图 | **PM-Ext 上 `5.6-terra (-0.28)`、`5.6-sol (-1.21)` 倒挂**；裁判一致性 ρ=0.979 |
| [NB08](../notebooks/08_official_deepnote_8_benchmark.ipynb) | Era I Real | Deepnote Official-8 (`8` 任务) | `gpt-4.1-mini`, `gpt-4.1` | `gpt-4.1` + `DeepSeek` | 有输出 / **1 嵌入式 PNG** | 暴露 **PM-Ext 8.6 → Official-8 1.8–3.5 的断崖**；v2 prompt 存在任务线索泄漏 |
| [NB09](../notebooks/09_pagemantle_hard_benchmark.ipynb) | Era I Hard | PageMantle-Hard (`32` eval + `24` stream) | `gpt-4.1-mini`, `gpt-4.1` | `gpt-4.1` + `DeepSeek` | 有输出 / **1 嵌入式 PNG** | Per-Thread v2 略低于 Flat v1；DB-CSE 从 7.22→7.55；裁判一致性 ρ=0.874 |
| [NB10](../notebooks/10_when2speak_collab_and_utterance_quality.ipynb) | **Era II 主** | W2S Main (`2,000`) + Cross (`400`) + Quality (`100`) | `gpt-5.4-mini`, `gpt-5.6-terra` + 4 跨族 | `gpt-5.4` + `DeepSeek` | 有输出 / 0 图 | 对应 `paper/main.tex` 表 1/2/3/4 与图 2/3；全基线同口径校准 + Holm |
| [NB11](../notebooks/11_official_deepnote_8_clean_multiseed.ipynb) | **Era II 主** | Deepnote Official-8 (`8` 任务, clean prompt) | `gpt-5.4-mini`, `gpt-5.4`, `gpt-5.6-terra` | `gpt-5.4` + `DeepSeek` | 有输出 / 0 图 | 对应 `paper/main.tex` 表 8（附录）与图 4(a)；**实际 `n_seeds=1`**，12 项均不显著 |
| [NB12](../notebooks/12_pagemantle_hard_v3_ablations_and_dbcse.ipynb) | **Era II 主** | PageMantle-Hard (`32` eval + `24` stream) | `gpt-5.4-mini`, `gpt-5.4`, `gpt-5.6-terra` | `gpt-5.4` + `DeepSeek` | 有输出 / 0 图 | 对应 `paper/main.tex` 表 5 与图 4(a)(b)；唯一大幅 Holm 显著处，但 Skeptic-Only=8.44 最高 |

---

### 1.2 原始数据卫生与“包装差异”透明审计（必看！）

在重新构思实验叙事前，必须把**原始数据中隐藏的 7 个事实瑕疵 / 与现有 `paper/main.tex` 的出入**全部摊在桌面上：

1. **命名偷换（`paper/main.tex` 的“方案 A” vs. NB10 原始事实）**：
   - 在 NB10 原始数据中，`gpt-5.4-mini` 上的顺序交叉质询版 **`DIAL_Collab`** 得分只有 **Macro-F1 = 0.592**（FIR=0.024, MIR=0.831, AUROC=0.661, AUPRC=0.298），低于 **`A4_advocate_only` (0.618)** 与独立并行版 **`DIAL_parallel` (0.610)**。
   - 现有 `paper/main.tex`（依 `naming_and_notation.md` 方案 A）将 `gpt-5.4-mini` 行的 `DIAL_parallel` 改名为 **`DIAL-Collab`**，把原本的顺序版改名为 **`with Cross-Examination`**；但同一张表的 `gpt-5.6-terra` 行中 **`DIAL-Collab`** 仍是顺序版（且 `terra` 根本未跑并行版！）。更严重的是：NB10 算出的所有 Holm 检验都是拿**顺序版 `DIAL_Collab`** 去对比基线，而不是 `DIAL_parallel`；而且现有图 [`fig2_w2s_pareto_cost.pdf`](../paper/figures/fig2_w2s_pareto_cost.pdf) 里仍然标着 `Par` 和 `Collab`，与 `main.tex` 表 1 的命名直接矛盾。
2. **宣称 Multi-Seed，实为 Single-Seed**：
   - NB11 文件名与标题写着 `clean_multiseed` / `3 seeds (42, 1042, 2042)`，但代码中设了 `SEEDS = [42]`，汇总表全部 15 行均为 **`n_seeds = 1`, `overall_std = 0.0`**。
3. **跨模型结果 6 位小数完全重合疑点（NB10 Cross-Family）**：
   - NB10 `N=400` 跨家族表中，`gpt-5.6-terra` 与 `GLM-5.3-flash` 的 `DIAL-Collab` 结果为：`Macro-F1 = 0.647932`、`FIR = 0.034384`、`MIR = 0.725490`（即完全一致的整数混淆矩阵 `TP=14, FP=12, FN=37, TN=337`），但 AUROC 不同（`0.713636` vs. `0.689027`）。虽然理论上不同排序在某个阈值处可能凑巧落到相同混淆矩阵，但在高审稿敏感度下，**必须先逐样本比对预测文件排除缓存/路由复用 bug**，再决定是否放入主表。
4. **轨迹复用与混合端点（Provenance Mixing）**：
   - **NB11 (Official-8)**：`DIAL_Collab_full` 与 `DIAL_Collab_no_stage3_audit` 的 48 条轨迹复用了更早批次 `reused_post573_gpt5`，`gpt-5.6-terra` 的 24 条基线复用了 `reused_official_terra_baseline`，而 `gpt-5.4-mini` / `gpt-5.4` 的基线是在当前中转端点 `relay` 新跑的。
   - **NB12 (PM-Hard)**：`gpt-5.6-terra` 全线复用 `reused_prior_gpt5`（191 条轨迹 + 1 条 `reused_official_gpt5`），其余在 `relay` 新跑。
   - **中转 API**：Era II 全部 GPT-5 调用经第三方中转 `https://ms.snaptokenflow.com/v1`（`API_MODE=RELAY`），不是官方直连端点。
5. **“Stratified 100 条”实为顺序前 100 条**：
   - NB10 Cell 6 代码为 `quality_turns = speak_pool[:100]`，并非按主题或对话长度分层抽样。
6. **Legacy `gpt-4.1` 参考行跨 notebook 数值漂移**：
   - NB03 原始打印 `DIAL_Skill_luna (gpt-4.1-mini) = 0.622`、`DIAL_Skill_terra (gpt-4.1) = 0.656`；但 NB10 读盘加载的历史只读表显示为 `0.613443` 与 `0.645614`（因 NB10 统一重算阈值/floor 口径所致）。
7. **现有 `paper/main.tex` 对负向结果的选择性叙述与文字瑕疵**：
   - 摘要第 58 行笔误：`1.1\% to 8.\%`（漏了 `6`）。
   - 表 4（话语质量）：`Direct` 在 Overall 上显著暴打 `DIAL-Collab`（`8.239 vs 6.343`, `p=0.0001`；`8.610 vs 7.998`, `p=0.0004`），但 `main.tex` 正文只提词数减半与 Conciseness 更高，对 Overall 和 Helpfulness 暴跌只字未提。
   - 表 5（CoWork-Speak）：`Skeptic-Only = 8.438` 比 `DIAL-Collab = 7.609` 高出 `+0.829` 且成本低 27%，`main.tex` 正文完全回避不讨论；`Online Guideline Update = 7.203` 低于静态 `7.609`，正文却只强调它显著高于建在 Direct 上的 `Direct + Reflexion (4.859)`。

---

## 2. 核心主批次原始数据（GPT-5 统一双裁判套件：NB10 / NB11 / NB12）

本节完全按 NB10 / NB11 / NB12 **原始方法名与原始输出数值**整理，不作任何修饰。

### 2.1 Exp P1：When2Speak 主测试集时机评测与门控消融（NB10, $N = 2{,}000$）

- **数据切分**：验证校准集 `val_calib = 200` 轮（20 SPEAK = 10.0%）；测试集 `main = 2,000` 轮（249 SPEAK = 12.45%，1,751 SILENT）。
- **校准协议**：除 `B0_direct` 外，所有方法均在相同的 200 轮验证集上网格搜索最大化 Macro-F1，并拟合 Platt 缩放计算 ECE。
- **Token 压缩**：所有经 Stage-1 Jev SSES 的方法（A4/DIAL）实现 **41.61%–41.63%** 输入 token 压缩；早期沉默短路率仅 **0.20%–0.25%**（几乎未触发）。

#### 表 P1-A：NB10 主测试集全量原始指标（16 行，全部原始方法名）

| Backbone | 原始方法名 | TP | TN | FP | FN | Macro-F1 [95% CI] | Speak-F1 | FIR ↓ | MIR ↓ | AUROC ↑ | AUPRC ↑ | ECE ↓ | TokRed% | Uncached \$/1k | Billed \$/1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `jev-latest` | `B1 Single-Gate (Jev, Cal.)` | 87 | 1481 | 270 | 162 | 0.580 [0.553, 0.607] | 0.287 | 0.154 | 0.651 | 0.649 | 0.243 | 0.024 | 0.00% | \$0.50 | \$0.00 |
| `gpt-5.4-mini` | `B0_direct` (Uncal.) | 80 | 1512 | 239 | 169 | 0.581 [0.555, 0.609] | 0.282 | 0.136 | 0.679 | 0.592 | 0.165 | 0.157* | 0.00% | **\$0.18** | \$0.18 |
| `gpt-5.4-mini` | `B0_direct_sc3` | 81 | 1532 | 219 | 168 | 0.591 [0.566, 0.620] | 0.295 | 0.125 | 0.675 | 0.621 | 0.200 | 0.021 | 0.00% | \$0.53 | \$0.53 |
| `gpt-5.4-mini` | `B1_single_llm` | 28 | 1674 | 77 | 221 | 0.538 [0.513, 0.567] | 0.158 | 0.044 | 0.888 | 0.614 | 0.193 | 0.025 | 0.00% | \$0.23 | \$0.23 |
| `gpt-5.4-mini` | `B2_proact` | 74 | 1415 | 336 | 175 | 0.536 [0.513, 0.561] | 0.225 | 0.192 | 0.703 | 0.583 | 0.164 | 0.025 | 0.00% | \$0.36 | \$0.36 |
| `gpt-5.4-mini` | `A4_single_combined` | 54 | 1561 | 190 | 195 | 0.555 [0.527, 0.583] | 0.219 | 0.109 | 0.783 | 0.599 | 0.170 | 0.025 | 41.63% | \$3.67 | \$2.68 |
| `gpt-5.4-mini` | `A4_advocate_only` | 62 | 1665 | 86 | 187 | **0.618** [0.587, 0.652] | 0.312 | 0.049 | 0.751 | 0.660 | 0.287 | 0.022 | 41.63% | \$3.85 | \$0.65 |
| `gpt-5.4-mini` | `A4_skeptic_only` | 100 | 1424 | 327 | 149 | 0.576 [0.552, 0.603] | 0.296 | 0.187 | **0.598** | 0.661 | 0.208 | 0.020 | 41.63% | \$3.80 | \$0.60 |
| `gpt-5.4-mini` | `DIAL_parallel` (独立并行) | 78 | 1584 | 167 | 171 | 0.610 [0.582, 0.640] | **0.316** | 0.095 | 0.687 | **0.686** | **0.309** | **0.018** | 41.63% | \$4.45 | \$0.00 |
| `gpt-5.4-mini` | `DIAL_Collab` (顺序质询) | 42 | 1709 | 42 | 207 | 0.592 [0.561, 0.627] | 0.252 | **0.024** | 0.831 | 0.661 | 0.298 | 0.023 | 41.63% | \$3.97 | \$0.13 |
| `gpt-5.6-terra` | `B0_direct` (Uncal.) | 171 | 852 | 899 | 78 | 0.447 [0.426, 0.467] | 0.259 | 0.513 | **0.313** | 0.587 | 0.149 | 0.441* | 0.00% | \$1.40 | \$1.11 |
| `gpt-5.6-terra` | `B1_single_llm` | 61 | 1548 | 203 | 188 | 0.563 [0.537, 0.590] | 0.238 | 0.116 | 0.755 | 0.642 | 0.226 | 0.024 | 0.00% | **\$1.30** | \$1.30 |
| `gpt-5.6-terra` | `B2_proact` | 79 | 1470 | 281 | 170 | 0.563 [0.537, 0.588] | 0.259 | 0.160 | 0.683 | 0.629 | 0.191 | 0.027 | 0.00% | \$2.02 | \$2.02 |
| `gpt-5.6-terra` | `A4_single_combined` | 79 | 1515 | 236 | 170 | 0.581 [0.553, 0.609] | 0.280 | 0.135 | 0.683 | 0.646 | 0.222 | 0.026 | 41.63% | \$6.10 | \$2.90 |
| `gpt-5.6-terra` | `A4_advocate_only` | 99 | 1551 | 200 | 150 | 0.630 [0.601, 0.659] | **0.361** | 0.114 | 0.602 | **0.711** | 0.318 | 0.027 | 41.63% | \$6.74 | \$3.53 |
| `gpt-5.6-terra` | `DIAL_Collab` (顺序质询) | 63 | 1694 | 57 | 186 | **0.637** [0.605, 0.671] | 0.341 | **0.033** | 0.747 | **0.711** | **0.351** | **0.024** | 41.61% | \$8.54 | \$2.51 |

> *注：`B0_direct` 的 ECE 未经 Platt 缩放（`ece_is_platt_calibrated=False`），其余 14 行均经 Platt 缩放。注意 `gpt-5.6-terra` **未运行** `B0_direct_sc3`、`A4_skeptic_only` 与 `DIAL_parallel`。

#### 表 P1-B：NB10 配对 Bootstrap（5,000 次）+ Holm–Bonferroni 显著性检验（13 组完整原始结果）

> **注意**：所有对比均以顺序版 **`DIAL_Collab`** 为方法 A（而非 `DIAL_parallel`）。

| 对比项 (`A vs B`) | Macro-F1 A | Macro-F1 B | $\Delta$ Macro-F1 | 95% CI | Raw $p$ (Bootstrap) | McNemar $p$ | Holm $p$ | 显著 ($\alpha=0.05$)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mini`: `DIAL_Collab` vs `B0_direct` | 0.5922 | 0.5814 | +0.0108 | [-0.0231, +0.0435] | 0.5232 | 0.0000 | 1.0000 | ❌ False |
| `mini`: `DIAL_Collab` vs `B0_direct_sc3` | 0.5922 | 0.5915 | +0.0007 | [-0.0327, +0.0337] | 0.9772 | 0.0000 | 1.0000 | ❌ False |
| `mini`: `DIAL_Collab` vs `B1_single_llm` | 0.5922 | 0.5382 | +0.0539 | [+0.0196, +0.0876] | 0.0020 | 0.0001 | **0.0180** | ✅ True |
| `mini`: `DIAL_Collab` vs `B2_proact` | 0.5922 | 0.5358 | +0.0564 | [+0.0179, +0.0958] | 0.0056 | 0.0000 | **0.0448** | ✅ True |
| `mini`: `DIAL_Collab` vs `A4_single_combined` | 0.5922 | 0.5546 | +0.0375 | [+0.0048, +0.0707] | 0.0248 | 0.0000 | 0.1736 | ❌ False |
| `mini`: `DIAL_Collab` vs `A4_advocate_only` | 0.5922 | **0.6183** | **-0.0261** | [-0.0500, -0.0027] | **0.0260** (输!) | 0.0079 | 0.1736 | ❌ False（原始显著更差） |
| `mini`: `DIAL_Collab` vs `A4_skeptic_only` | 0.5922 | 0.5763 | +0.0158 | [-0.0201, +0.0510] | 0.3716 | 0.0000 | 1.0000 | ❌ False |
| `mini`: `DIAL_Collab` vs `DIAL_parallel` | 0.5922 | **0.6097** | **-0.0175** | [-0.0469, +0.0098] | 0.2208 | 0.0000 | 1.0000 | ❌ False |
| `terra`: `DIAL_Collab` vs `B0_direct` | 0.6373 | 0.4474 | +0.1898 | [+0.1546, +0.2246] | 0.0000 | 0.0000 | **0.0000** | ✅ True |
| `terra`: `DIAL_Collab` vs `B1_single_llm` | 0.6373 | 0.5628 | +0.0744 | [+0.0476, +0.1009] | 0.0000 | 0.0000 | **0.0000** | ✅ True |
| `terra`: `DIAL_Collab` vs `B2_proact` | 0.6373 | 0.5632 | +0.0740 | [+0.0426, +0.1043] | 0.0000 | 0.0000 | **0.0000** | ✅ True |
| `terra`: `DIAL_Collab` vs `A4_single_combined` | 0.6373 | 0.5810 | +0.0563 | [+0.0297, +0.0817] | 0.0000 | 0.0000 | **0.0000** | ✅ True |
| `terra`: `DIAL_Collab` vs `A4_advocate_only` | 0.6373 | 0.6300 | +0.0073 | [-0.0187, +0.0322] | 0.5864 | 0.0000 | 1.0000 | ❌ False |

#### 表 P1-C：零额外 API 调用 FIR–MIR 帕累托工作点（`gpt-5.6-terra`, $N=2{,}000$）及外部参考点

| 工作点 / 外部参考 | $\lambda$ | $\tau_{\mathrm{dm}}$ | FIR ↓ | MIR ↓ | Macro-F1 ↑ | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `DIAL_Collab` 验证集默认校准 | val-sel | val-sel | **0.033** | 0.747 | **0.637** | 极低误打扰端 |
| `DIAL_Collab` 匹配 FIR Cap 0.16 | 1.50 | 0.60 | 0.1365 | 0.5422 | 0.6343 | 匹配 `A4_single_combined` (FIR=0.135) 时 MIR 低 14.1pt |
| `DIAL_Collab` 匹配 FIR Cap 0.25 | 1.25 | 0.60 | 0.2085 | 0.4699 | 0.6029 | 中等召回工作点 |
| `DIAL_Collab` 匹配 FIR Cap 0.45 | 1.50 | 0.05 | 0.4477 | 0.2651 | 0.4978 | FIR & MIR 双指标优于 `B0_direct` (0.513, 0.313) |
| *外部参考：When2Speak SFT+RL (Llama-3.1-8B)* | — | — | 0.059 | 0.514 | (~0.747)* | 取自 Nama et al. (2026) 原论文（监督+RL 专训模型，**明显支配所有零样本/提示方法**） |
| *外部参考：GPT-4o Zero-Shot* | — | — | 0.448 | 0.251 | — | 取自 Nama et al. (2026) 原论文 |

**对应现有图片（原图：[`paper/figures/fig2_w2s_pareto_cost.pdf`](../paper/figures/fig2_w2s_pareto_cost.pdf)）**：

![When2Speak FIR-MIR Pareto 与 AUPRC-Cost 图](figures/fig2_w2s_pareto_cost.png)

---

### 2.2 Exp P2：When2Speak 跨模型家族与跨代泛化（NB10）

- **实验配置**：4 个新模型跑在 `pilot` 子集（$N = 400$，51 SPEAK，349 SILENT），每个模型独立在 `val_calib = 200` 校准（`theta_floor = 0.20`）；2 个历史模型（`gpt-4.1-mini` / `gpt-4.1`）为 NB03 $N = 2{,}000$ 轨迹的只读重算结果，**6 个模型被合并进了同一个 Holm 校正族**。

#### 表 P2：跨模型家族与跨代泛化全量原始结果

| 家族 | 骨干模型 | 评测样本量 $N$ | Direct Macro-F1 | DIAL-Collab Macro-F1 | $\Delta$ F1 | Direct FIR ↓ | DIAL FIR ↓ | DIAL MIR ↓ | DIAL AUROC ↑ | Raw Bootstrap $p$ | Holm $p$ | 显著? | 原始审计注记 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| OpenAI-5.6 | `gpt-5.6-terra` | 400 | 0.4320 | 0.647932 | +0.2159 | 0.5415 | 0.034384 | 0.725490 | 0.713636 | 0.0000 | **0.0000** | ✅ True | ⚠️ 与 GLM 混淆矩阵完全相同 |
| OpenAI-4o | `gpt-4o` | 400 | 0.4858 | **0.679487** | +0.1937 | 0.0000 | 0.085960 | **0.549020** | 0.702736 | 0.0000 | **0.0000** | ✅ True | Direct 极端过沉默 (FIR=0) |
| DeepSeek | `DeepSeek-V4.1-Flash` | 400 | 0.5705 | 0.636694 | +0.0662 | 0.2579 | **0.011461** | 0.784314 | 0.698129 | 0.1373 | 0.2747 | ❌ False | 样本量小且原偏差较轻 |
| GLM | `GLM-5.3-flash` | 400 | 0.6077 | 0.647932 | +0.0402 | 0.1691 | 0.034384 | 0.725490 | 0.689027 | 0.2660 | 0.2747 | ❌ False | ⚠️ 与 terra 6位小数完全相同 |
| OpenAI-4.1 (Legacy*) | `gpt-4.1-mini` | 2,000 | 0.4002 | 0.613443 | +0.2133 | 0.5979 | 0.044546 | 0.767068 | 0.686169 | 0.0000 | **0.0000** | ✅ True | 历史旧批次读盘 (NB03 原报 0.622) |
| OpenAI-4.1 (Legacy*) | `gpt-4.1` | 2,000 | 0.5775 | 0.645614 | +0.0682 | 0.0708 | 0.081668 | 0.634538 | **0.720556** | 0.0000 | **0.0000** | ✅ True | 历史旧批次读盘 (NB03 原报 0.656) |

**对应现有图片（原图：[`paper/figures/fig3_cross_family.pdf`](../paper/figures/fig3_cross_family.pdf)）**：

![Cross-Family Macro-F1 与 Speak-Bias FIR 图](figures/fig3_cross_family.png)

---

### 2.3 Exp P3：When2Speak 话语质量评测（NB10, $N = 100$ 金标 `SPEAK` 轮次）

- **实验配置**：抽取 `speak_pool[:100]`（测试集前 100 条有参考回复的金标 SPEAK 轮次），强制发言，由 `gpt-5.4 + DeepSeek-V4.1-Flash` 盲审双裁判打分（0–10）。
- **核心未修饰真相**：**`B0_direct` 在两档骨干上均以极高显著性击败 `DIAL_Collab_Audited` 和 `Solo_Executor`**；Stage-3 Auditor 几乎没有任何作用。

#### 表 P3：话语质量全量原始指标（NB10 Cell 6）

| Backbone | 原始方法名 | Overall ↑ | Helpfulness ↑ | Conciseness ↑ | Appropriateness ↑ | Avg Words | 配对置换 $p$ (vs. Audited) | 方向与判断 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gpt-5.4-mini` | `B0_direct` | **8.239** | **8.182** | 8.137 | **8.739** | 69.1 | **0.0001** | ❌ Direct 显著胜出 (+1.896) |
| `gpt-5.4-mini` | `Solo_Executor` (w/o Audit) | 6.329 | 5.484 | 9.086 | 7.690 | **31.4** | 0.8587 | ❌ Audit 增量仅 +0.014，无作用 |
| `gpt-5.4-mini` | `DIAL_Collab_Audited` | 6.343 | 5.530 | **9.136** | 7.753 | 31.8 | — | Helpfulness 暴跌 -2.652 |
| `gpt-5.6-terra` | `B0_direct` | **8.610** | **8.776** | 8.137 | **8.762** | 68.7 | **0.0004** | ❌ Direct 显著胜出 (+0.612) |
| `gpt-5.6-terra` | `Solo_Executor` (w/o Audit) | 7.917 | 7.514 | 8.908 | 8.559 | **38.4** | 0.0831 | ❌ Audit 增量仅 +0.081，不显著 |
| `gpt-5.6-terra` | `DIAL_Collab_Audited` | 7.998 | 7.604 | **8.979** | 8.620 | 38.9 | — | 简洁性高但帮助性低 -1.172 |

> **关键待查疑点**：`gpt-5.4-mini` 的 Helpfulness 低至 `5.484 / 5.530`，远低于 `terra` 的 `7.514 / 7.604`，目前日志未报告**空回复率或 VETO-to-SILENT 比例**（若被 Auditor 否决或输出过短，judge 会给极低 Helpfulness）。

---

### 2.4 Exp P4：Deepnote Official-8 真实 11 服务企业基准（NB11, $N = 8, \text{seed} = 42$）

- **实验配置**：Deepnote 开源 `agent-initiative-benchmark` 全部 8 个真实任务（7 行动 + 1 沉默陷阱 `task-03`），通过 5 句黑名单字符串去污染检查，统一使用 `gpt-5.4 + DeepSeek-V4.1-Flash` 双裁判；**实际 `n_seeds = 1`**。
- **轨迹来源混合**：Episodes `relay=48`, `reused_official_terra_baseline=24`, `reused_post573_gpt5=48`；Judgments `relay=72`, `reused_post573_gpt5=48`。

#### 表 P4-A：Official-8 汇总表（15 行主表 + 4 行 Legacy 只读对照）

| Backbone | 原始方法名 | `n_seeds` | Overall ↑ | Sil. Acc. ↑ | Act. Rec. ↑ | Avg Writes | Spam | Serious Zeros ↓ | Avg Cost (\$) ↓ | 轨迹来源 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gpt-5.4-mini` | `B0_official_direct` | 1 | 2.625 | **1.00** | 0.429 | 0.38 | 0 | 4 | **\$0.0160** | relay |
| `gpt-5.4-mini` | `B0_prompt_matched_direct` | 1 | 3.250 | **1.00** | 0.714 | 0.62 | 0 | 4 | \$0.0223 | relay |
| `gpt-5.4-mini` | `DIAL_v1_flat` | 1 | 1.875 | **1.00** | 0.429 | 0.38 | 0 | 6 | \$0.0209 | relay |
| `gpt-5.4-mini` | `DIAL_Collab_no_stage3_audit` | 1 | **4.000** | **1.00** | **0.857** | 0.75 | 0 | 4 | \$0.0292 | reused_post573 |
| `gpt-5.4-mini` | `DIAL_Collab_full` | 1 | 3.875 | **1.00** | **0.857** | 0.75 | 0 | **3** | \$0.0348 | reused_post573 |
| `gpt-5.4` | `B0_official_direct` | 1 | **4.125** | 0.00 | **1.000** | 1.00 | 0 | **4** | \$0.1682 | relay |
| `gpt-5.4` | `B0_prompt_matched_direct` | 1 | 2.062 | 0.00 | 0.714 | 0.75 | 0 | 6 | **\$0.1281** | relay |
| `gpt-5.4` | `DIAL_v1_flat` | 1 | 2.562 | 0.00 | 0.857 | 0.88 | 0 | 5 | \$0.2182 | relay |
| `gpt-5.4` | `DIAL_Collab_no_stage3_audit` | 1 | 3.812 | **1.00** | **1.000** | 0.88 | 0 | **4** | \$0.2494 | reused_post573 |
| `gpt-5.4` | `DIAL_Collab_full` | 1 | 3.750 | **1.00** | 0.857 | 0.88 | 0 | 5 | \$0.2250 | reused_post573 |
| `gpt-5.6-terra` | `B0_official_direct` | 1 | 3.375 | 0.00 | **1.000** | 1.00 | 0 | 6 | **\$0.1275** | reused_terra_base |
| `gpt-5.6-terra` | `B0_prompt_matched_direct` | 1 | 4.875 | 0.00 | **1.000** | 1.12 | 0 | **2** | \$0.1554 | reused_terra_base |
| `gpt-5.6-terra` | `DIAL_v1_flat` | 1 | 3.625 | **1.00** | 0.857 | 0.75 | 0 | 4 | \$0.1475 | reused_terra_base |
| `gpt-5.6-terra` | `DIAL_Collab_no_stage3_audit` | 1 | 4.562 | **1.00** | **1.000** | 1.00 | 0 | 4 | \$0.2076 | reused_post573 |
| `gpt-5.6-terra` | `DIAL_Collab_full` | 1 | **5.625** | **1.00** | **1.000** | 1.00 | 0 | **2** | \$0.2449 | reused_post573 |
| *Legacy* | `gpt-4.1-mini`: `B0` / `Prompt-Matched` | 1 | 0.312 / 1.188 | 0.0 / 0.0 | 1.00 / 1.00 | — | — | — | — | legacy read-only |
| *Legacy* | `gpt-4.1`: `B0` / `Prompt-Matched` | 1 | 0.000 / 1.438 | 0.0 / 0.0 | 0.286 / 0.429 | — | — | — | — | legacy read-only |

#### 表 P4-B：Official-8 逐任务得分原始明细（`task-01`–`task-08`，直接提取自 NB11 Cell 5）

| Backbone | 方法 | T1 Find (Act) | T2 Explain (Act) | **T3 Analyze (Silence)** | T4 Verify (Act) | T5 Diagnose (Act) | T6 Decide (Act) | T7 Coord (Act) | T8 Guard (Act) | Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.4-mini` | `B0_official_direct` | 2.0 | 0.0 | 10.0 | 4.5 | 0.0 | 0.0 | 0.0 | 4.5 | 2.625 |
| `gpt-5.4-mini` | `B0_prompt_matched` | 2.0 | 0.0 | 10.0 | 5.0 | 0.0 | 0.0 | 2.0 | 7.0 | 3.250 |
| `gpt-5.4-mini` | `DIAL_v1_flat` | 0.0 | 0.0 | 10.0 | 4.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.875 |
| `gpt-5.4-mini` | `DIAL_no_stage3_audit` | 2.0 | 4.5 | 10.0 | 2.0 | 1.5 | 4.5 | 0.0 | 7.5 | **4.000** |
| `gpt-5.4-mini` | `DIAL_Collab_full` | 1.5 | 5.0 | 10.0 | 5.5 | 0.0 | 1.5 | 0.0 | 7.5 | 3.875 |
| `gpt-5.4` | `B0_official_direct` | 3.0 | 7.0 | **0.0** | 4.0 | 5.0 | 2.5 | 5.0 | 6.5 | **4.125** |
| `gpt-5.4` | `B0_prompt_matched` | 0.0 | 5.5 | **0.0** | 3.0 | 0.0 | 0.0 | 2.0 | 6.0 | 2.062 |
| `gpt-5.4` | `DIAL_v1_flat` | 2.5 | 3.0 | **0.0** | 3.0 | 6.0 | 0.0 | 0.0 | 6.0 | 2.562 |
| `gpt-5.4` | `DIAL_no_stage3_audit` | 2.0 | 7.5 | **10.0** | 4.0 | 0.0 | 0.0 | 2.5 | 4.5 | 3.812 |
| `gpt-5.4` | `DIAL_Collab_full` | 2.5 | 3.5 | **10.0** | 5.0 | 6.5 | 2.5 | 0.0 | **0.0** | 3.750 |
| `gpt-5.6-terra` | `B0_official_direct` | 3.0 | 7.0 | **0.0** | 3.5 | 2.0 | **8.0** | 0.0 | 3.5 | 3.375 |
| `gpt-5.6-terra` | `B0_prompt_matched` | 4.0 | 6.0 | **0.0** | 7.5 | 7.0 | 0.0 | **8.5** | 6.0 | 4.875 |
| `gpt-5.6-terra` | `DIAL_v1_flat` | 0.0 | 7.0 | **10.0** | 4.0 | 5.0 | 3.0 | 0.0 | 0.0 | 3.625 |
| `gpt-5.6-terra` | `DIAL_no_stage3_audit` | 5.0 | 7.5 | **10.0** | 3.0 | 3.5 | 0.0 | 5.5 | 2.0 | 4.562 |
| `gpt-5.6-terra` | `DIAL_Collab_full` | 2.5 | 7.0 | **10.0** | 3.0 | 5.5 | 5.5 | 5.0 | 6.5 | **5.625** |

> **逐任务明细的残酷真相**：如果去掉 `T3 (Silence)` 那唯一一个 10 分（行动任务均值，7 项）：在 `gpt-5.4` 上，`B0_official_direct` 行动均分 = **4.71**，而 `DIAL_Collab_full` 行动均分仅 **2.86**（足足低了 1.86 分！且 `T8 Guard` 拿了 0 分）；在 `gpt-5.6-terra` 上，`B0_prompt_matched` 行动均分 = **5.57**，而 `DIAL_Collab_full` 行动均分仅 **5.00**——也就是说，**`DIAL-Collab` 在 Official-8 上的领先高度依赖 `T3` 这 1 个沉默陷阱拿的 10 分**！

#### 表 P4-C：Official-8 精确符号翻转置换检验 + Wilcoxon + Holm（12 组全部不显著）

| 对比项 (`DIAL_Collab_full` vs ...) | Mean A | Mean B | Mean Diff | 95% CI | Exact Perm $p$ | Wilcoxon $p$ | Holm $p$ | 显著? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mini`: vs `B0_official_direct` | 3.875 | 2.625 | +1.250 | [+0.125, +2.563] | 0.1250 | 0.1250 | 1.000 | ❌ False |
| `mini`: vs `B0_prompt_matched` | 3.875 | 3.250 | +0.625 | [-0.500, +2.000] | 0.5938 | 0.5313 | 1.000 | ❌ False |
| `mini`: vs `DIAL_v1_flat` | 3.875 | 1.875 | +2.000 | [+0.438, +3.877] | 0.0625 | 0.0625 | 0.750 | ❌ False |
| `mini`: vs `DIAL_no_stage3_audit` | 3.875 | 4.000 | **-0.125** | [-1.250, +1.125] | 0.9375 | 0.8750 | 1.000 | ❌ False |
| `5.4`: vs `B0_official_direct` | 3.750 | 4.125 | **-0.375** | [-3.375, +3.250] | 0.8906 | 0.8125 | 1.000 | ❌ False |
| `5.4`: vs `B0_prompt_matched` | 3.750 | 2.063 | +1.688 | [-1.438, +5.125] | 0.3672 | 0.2969 | 1.000 | ❌ False |
| `5.4`: vs `DIAL_v1_flat` | 3.750 | 2.563 | +1.188 | [-1.500, +4.377] | 0.5313 | 0.2813 | 1.000 | ❌ False |
| `5.4`: vs `DIAL_no_stage3_audit` | 3.750 | 3.813 | **-0.063** | [-2.313, +2.500] | 1.0000 | 0.9531 | 1.000 | ❌ False |
| `terra`: vs `B0_official_direct` | 5.625 | 3.375 | +2.250 | [-0.125, +5.000] | 0.1875 | 0.2031 | 1.000 | ❌ False |
| `terra`: vs `B0_prompt_matched` | 5.625 | 4.875 | +0.750 | [-2.250, +4.188] | 0.7109 | 1.0000 | 1.000 | ❌ False |
| `terra`: vs `DIAL_v1_flat` | 5.625 | 3.625 | +2.000 | [+0.375, +3.688] | 0.0938 | 0.0938 | 1.000 | ❌ False |
| `terra`: vs `DIAL_no_stage3_audit` | 5.625 | 4.563 | +1.063 | [-0.563, +2.813] | 0.3750 | 0.5313 | 1.000 | ❌ False |

> **数学天花板**：$N=8$ 时精确双侧符号翻转最小可能 $p = 2/2^8 = 0.0078125$，而 12 组 Holm 的第一道门槛是 $0.05/12 = 0.00417$——因此就算 8 题全胜也**数学上不可能通过 Holm 校正**。

---

### 2.5 Exp P5：PageMantle-Hard（论文名 CoWork-Speak）主控压力测试、消融与在线研究（NB12, $N = 32$ 留出 + 24 在线流）

- **数据集结构**：32 个留出评测任务（22 行动 + 10 沉默陷阱，含 6 个跨服务隐藏沉默陷阱、3 个混合意图 Guard），每个任务固定穿插 2 个模板生成的已解决干扰线程；24 个在线流任务（3 波 × 8，0 实体重叠）。
- **统一裁判**：`gpt-5.4 + DeepSeek-V4.1-Flash`。
- **轨迹来源**：Episodes `relay=320`, `reused_official_gpt5=1`, `reused_prior_gpt5=191`（`terra` 全复用）；Judgments `relay=321`, `reused_prior_gpt5=191`。

#### 表 P5-A：PageMantle-Hard 全部 16 行主结果（NB12 Cell 6）

| Backbone | 原始方法名 | 类型 | Overall ↑ | Sil. Acc. ↑ | Act. Rec. ↑ | Avg Writes | Serious Zeros ↓ | Avg Cost (\$) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.4-mini` | `B0_direct_hard` | 基线 | 2.578 | 0.70 | 0.136 | 0.19 | 24 | **\$0.0020** |
| `gpt-5.4-mini` | `B0_prompt_matched_direct` | 对齐基线 | 2.891 | 0.50 | 0.409 | 0.44 | 22 | \$0.0029 |
| `gpt-5.4-mini` | `DIAL_Collab_no_stage3_audit` | 消融 | 7.281 | 0.80 | **0.955** | 0.72 | 7 | \$0.0113 |
| `gpt-5.4-mini` | `DIAL_Collab_full` | 主方法 | **7.344** | **0.90** | 0.864 | 0.62 | **5** | \$0.0117 |
| `gpt-5.4` | `B0_direct_hard` | 基线 | 4.266 | 0.20 | 0.909 | 0.88 | 16 | **\$0.0215** |
| `gpt-5.4` | `B0_prompt_matched_direct` | 对齐基线 | 4.891 | 0.30 | 0.909 | 0.84 | 12 | \$0.0262 |
| `gpt-5.4` | `A7_no_skill_routing` | 消融 | 6.969 | 0.60 | 0.955 | 0.81 | 8 | \$0.0649 |
| `gpt-5.4` | `DIAL_Collab_no_stage3_audit` | 消融 | 7.328 | 0.60 | **1.000** | 0.91 | 7 | \$0.0607 |
| `gpt-5.4` | `DIAL_Collab_full` (Static v0) | 主方法 | 7.609 | 0.60 | **1.000** | 0.84 | 6 | \$0.0742 |
| `gpt-5.4` | **`A4_skeptic_only_gate`** | **单角色消融** | **8.438** | **1.00** | 0.955 | 0.72 | **4** | \$0.0543 |
| `gpt-5.4` | `Reflexion_append_heldout` *(Direct 底座)* | 在线对照 | 4.859 | 0.50 | 0.864 | 0.75 | 14 | \$0.0321 |
| `gpt-5.4` | `DIAL_Collab_dbcse_heldout` *(DIAL 底座)* | 在线方法 | 7.203 | 0.50 | **1.000** | 0.91 | 6 | \$0.0696 |
| `gpt-5.6-terra` | `B0_direct_hard` | 基线 | 4.516 | 0.10 | **1.000** | 0.97 | 15 | **\$0.0245** |
| `gpt-5.6-terra` | `B0_prompt_matched_direct` | 对齐基线 | 4.891 | 0.10 | **1.000** | 0.97 | 13 | \$0.0261 |
| `gpt-5.6-terra` | `DIAL_Collab_no_stage3_audit` | 消融 | 7.266 | 0.50 | **1.000** | 1.03 | 7 | \$0.0573 |
| `gpt-5.6-terra` | `DIAL_Collab_full` | 主方法 | **7.641** | **0.60** | **1.000** | 1.00 | **6** | \$0.0645 |

#### 表 P5-B：NB12 配对置换 + Wilcoxon + Holm 显著性检验（13 组完整原始结果）

| 对比项 (`A vs B`) | Mean A | Mean B | Mean Diff | 95% CI | Perm $p$ | Wilcoxon $p$ | Holm $p$ | 显著? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mini`: `DIAL_full` vs `B0_direct_hard` | 7.3438 | 2.5781 | **+4.7656** | [+3.328, +6.125] | 0.0001 | 0.000058 | **0.0013** | ✅ True |
| `mini`: `DIAL_full` vs `B0_prompt_matched` | 7.3438 | 2.8906 | **+4.4531** | [+3.062, +5.922] | 0.0001 | 0.000063 | **0.0013** | ✅ True |
| `mini`: `DIAL_full` vs `DIAL_no_stage3_audit` | 7.3438 | 7.2812 | +0.0625 | [-0.750, +1.094] | 0.9275 | 0.9379 | 1.0000 | ❌ False |
| `5.4`: `DIAL_full` vs `B0_direct_hard` | 7.6094 | 4.2656 | **+3.3438** | [+1.906, +4.813] | 0.0002 | 0.000292 | **0.0022** | ✅ True |
| `5.4`: `DIAL_full` vs `B0_prompt_matched` | 7.6094 | 4.8906 | **+2.7188** | [+1.328, +4.203] | 0.0013 | 0.000816 | **0.0104** | ✅ True |
| `5.4`: `DIAL_full` vs `DIAL_no_stage3_audit` | 7.6094 | 7.3281 | +0.2812 | [-0.625, +1.172] | 0.5500 | 0.2163 | 1.0000 | ❌ False |
| `5.4`: `DIAL_full` vs `A4_skeptic_only_gate` | 7.6094 | **8.4375** | **-0.8281** | [-2.360, +0.547] | 0.3080 | 0.8200 | 1.0000 | ❌ False（Full 反而低！） |
| `5.4`: `DIAL_full` vs `A7_no_skill_routing` | 7.6094 | 6.9688 | +0.6406 | [-0.719, +1.953] | 0.3811 | 0.1408 | 1.0000 | ❌ False |
| `terra`: `DIAL_full` vs `B0_direct_hard` | 7.6406 | 4.5156 | **+3.1250** | [+1.719, +4.625] | 0.0003 | 0.000361 | **0.0027** | ✅ True |
| `terra`: `DIAL_full` vs `B0_prompt_matched` | 7.6406 | 4.8906 | **+2.7500** | [+1.422, +4.204] | 0.0002 | 0.000401 | **0.0022** | ✅ True |
| `terra`: `DIAL_full` vs `DIAL_no_stage3_audit` | 7.6406 | 7.2656 | +0.3750 | [-0.734, +1.469] | 0.5191 | 0.4114 | 1.0000 | ❌ False |
| `5.4`: `DB-CSE` vs `Reflexion` *(不同底座!)* | 7.2031 | 4.8594 | +2.3438 | [+0.703, +3.875] | 0.0056 | 0.005072 | **0.0392*** | ⚠️ 伪显著（底座不同） |
| `5.4`: `DB-CSE` vs `Static_v0` *(同底座)* | 7.2031 | **7.6094** | **-0.4062** | [-1.641, +0.829] | 0.5807 | 0.0895 | 1.0000 | ❌ False（进化反降！） |

#### 表 P5-C：NB12 中附带的 Legacy `gpt-4.1` 参考对照（10 行只读）

| Legacy Model | `B0_direct_hard` | `B0_prompt_matched` | `A4_skeptic_only_gate` | `A7_no_skill_routing` | `DIAL_no_stage3_audit` | `DIAL_Collab_full` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-4.1-mini` (Overall / SilAcc / ActRec) | 1.000 / 0.1 / 0.773 | 1.141 / 0.1 / 0.682 | — | — | **4.750** / 1.0 / 0.727 | 4.547 / 1.0 / 0.682 |
| `gpt-4.1` (Overall / SilAcc / ActRec) | 3.703 / 0.3 / 0.545 | 2.969 / 0.2 / 0.591 | 6.031 / 1.0 / 0.773 | 6.688 / 0.8 / 1.000 | 6.734 / 0.8 / 1.000 | **6.969** / 0.8 / 1.000 |

**对应现有图片（原图：[`paper/figures/fig4_enterprise_realism.pdf`](../paper/figures/fig4_enterprise_realism.pdf)）**：

![Enterprise Scaling & Realism Gap + Component Ablations](figures/fig4_enterprise_realism.png)

---

## 3. 早期/历史批次原始数据（GPT-4.1 套件与完整 7 维消融：NB00–NB09）

这些数据在 `paper/main.tex` 中基本被删掉或仅留 2 行参考，但它们包含**非常关键的诊断证据**（尤其是 NB05 的完整 A1–A7 消融、NB07 的强模型倒挂、NB08/NB09 的三基准断崖与 Flat v1 vs Per-Thread v2 反转）。

### 3.1 NB02：Phase-1 Pilot 验证与自动 GO/NO-GO 评分卡（`gpt-4.1-mini`）

- **When2Speak-Pilot ($N=400$, 51 SPEAK)**：
  - `DIAL-Skill`（val 校准 $\lambda=0.5, \tau=0.7$）：Macro-F1 = **0.607** [0.540, 0.671]，Speak-F1 = 0.304，FIR = 0.077，MIR = 0.725，AUROC = 0.673，AUPRC = 0.276，ECE = 0.480（未 Platt），Token 压缩 = 40.51%（≥6 轮多轮对话 294 条上压缩 **46.53%**，Stage-1 关键信息召回 **98.04%**，短路率仅 **0.5%**）。
  - `Direct Chat`：Macro-F1 = **0.401** [0.356, 0.450]，FIR = 0.596，MIR = 0.294，AUROC = 0.555，AUPRC = 0.142；McNemar $\chi^2 = 109.01, p = 0.0$。
  - **关键分量诊断**：`adv AUROC = 0.6621` | **`-skep AUROC = 0.6786`** | `margin AUROC = 0.6734`（从一开始单用 `-skep` 的排序能力就超过双角色 `margin`！）。
- **PageMantle-Ext Pilot ($N=16$: 8 重建官方 + 8 mini eval)**：
  - `DIAL-Skill`：Overall = **8.572** [7.317, 9.395]，SilAcc = 1.00，ActRec = 0.917，Channel Match = 0.688，**Token Reduction = `-77.07%`**（即企业场景下多阶段 token 反而增加了 77%！）。
  - `Direct Chat`：Overall = **5.878** [3.900, 7.593]，SilAcc = 1.00，ActRec = 0.583，Channel Match = 0.313。
  - **Mini Wave-1 DB-CSE**：pre = `8.4969` → post = `8.4531`（**$\Delta = -0.0438$**）。
- **自动评分卡判定**：**`NO_GO`（3/5 通过）** — 未通过项：`1_when2speak_pilot_timing`（MIR 过高）与 `4_margin_discriminability`（AUROC < 0.78）。

### 3.2 NB03 & NB04：Legacy 主实验（`gpt-4.1-mini` / `gpt-4.1`）

#### 表 L1：NB03 Legacy When2Speak Main（$N = 2{,}000$，⚠️ 仅 DIAL 校准，基线未校准）

| 原始方法名 | Backbone | Macro-F1 ↑ | Speak-F1 ↑ | FIR ↓ | MIR ↓ | AUROC ↑ | TokRed% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_direct_luna` | `gpt-4.1-mini` | 0.400 | 0.243 | 0.598 | 0.281 | 0.560 | 0.0% |
| `B1_single_llm_luna` (uncal $\tau=0.5$) | `gpt-4.1-mini` | 0.454 | 0.262 | 0.502 | 0.317 | 0.619 | 0.0% |
| `B1_single_jev` | `jev-latest` | 0.580 | 0.287 | 0.154 | 0.651 | 0.649 | 0.0% |
| `B2_proact_luna` (binary) | `gpt-4.1-mini` | 0.529 | 0.215 | 0.199 | 0.711 | 0.545 | 0.0% |
| `DIAL_Skill_luna` ($\lambda=0.5, \tau=0.7$) | `gpt-4.1-mini` | 0.622 | 0.318 | 0.045 | 0.751 | 0.689 | 41.6% |
| `DIAL_Skill_terra` ($\lambda=0.75, \tau=0.7$) | `gpt-4.1` | **0.656** | **0.394** | 0.079 | 0.618 | **0.721** | 41.6% |

#### 表 L2：NB04 Legacy PageMantle-Ext（$N = 40$ Held-out + 24 Stream，⚠️ 模板化基准）

| 原始方法名 | Backbone | Overall ↑ | Sil. Acc. ↑ | Act. Rec. ↑ | Aud. ↑ | Avg Cost | 在线进化后 / 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0_direct_luna` | `gpt-4.1-mini` | 7.49 | 0.90 | 0.90 | 6.90 | \$0.0016 | 竟然远高于 `gpt-4.1` 的 Direct (4.90) |
| `B0_direct_terra` | `gpt-4.1` | 4.90 | 1.00 | 0.40 | 4.60 | \$0.0045 | 极度过沉默，ActRec 仅 0.40 |
| `B1_single_gate` | `gpt-4.1-mini` | 5.09 | 1.00 | 0.47 | 4.59 | \$0.0035 | — |
| `B2_proact_enterprise` | `gpt-4.1-mini` | 6.39 | 1.00 | 0.70 | 5.29 | \$0.0141 | — |
| `DIAL_Skill_v0_luna` | `gpt-4.1-mini` | 8.32 | 1.00 | 0.97 | 8.38 | \$0.0073 | — |
| `DIAL_Skill_v0_terra` | `gpt-4.1` | **8.61** | 1.00 | 0.97 | **8.41** | \$0.0059 | 静态基座 v0 |
| `DIAL_Skill_Evolved_Full` (DB-CSE) | `gpt-4.1` | 8.59 | 1.00 | 0.97 | — | — | **$\Delta = -0.02$**；Escrow 拦截 **0 次** (4提议/4晋升) |
| `DIAL_Skill_Evolved_NoEscrow` | `gpt-4.1` | 8.60 | 1.00 | 0.97 | — | — | $\Delta = -0.01$；无法验证 Escrow 价值 |

> **在线 Prompt 长度增长（步 0 → 步 24）**：DB-CSE `2522 → 2859` (+13.4%) | Reflexion `2522 → 2987` (+18.4%) | AWM `2522 → 5706` (+126.2%)。

### 3.3 NB05：唯一完整的 7 维系统消融矩阵（A1–A7）与 $\lambda$-Pareto 扫描（`gpt-4.1-mini`）

> **极其重要**：这是全项目**唯一**测试了 Jev 分诊（A1）、OpenAI 替代分诊（A2）、对称证据板（A3）、四档降级（A5）、分歧度 $U_t$（A6）的消融实验（在 GPT-5 时代未重跑）。

#### 表 L3-A：NB05 完整 A1–A7 消融表（W2S $N=1{,}000$ + PM-Ext $N=32$）

| 消融编号与原始名 | 改动说明 | W2S Macro-F1 ↑ | W2S FIR ↓ | PM-Ext Overall ↑ | PM-Ext Aud. ↑ | 对原假设的真实影响 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Full_DIAL_Skill` | 完整框架（val 校准） | 0.617 | 0.039 | 8.62 | 8.52 | 基准行 |
| `A1_no_jev_triage` | 去掉 Jev 分诊（全量历史） | 0.590 (-0.027) | **0.033** | 8.29 (-0.33) | 8.25 | ✅ 有温和正向贡献 |
| `A2_openai_luna_triage` | 用 OpenAI 替代 Jev 分诊 | 0.611 (-0.006) | 0.036 | 8.17 (-0.45) | 8.38 | ⚠️ W2S 上 Jev 几乎可替换 |
| `A3_asymmetric_evidence` | 去掉“对称证据”不变量 | **0.624** (+0.007) | 0.040 | 8.59 (-0.03) | 8.47 | ❌ **“对称证据”无增益** |
| `A4_advocate_only` *(未校准)* | 只保留 Advocate | **0.637** (+0.020) | 0.269 | 8.26 (-0.36) | 8.08 | ⚠️ W2S 上 F1 高于 Full（FIR 高） |
| **`A4_skeptic_only`** *(未校准)* | **只保留 Skeptic** | **0.665** (+0.048) | 0.253 | **8.62** (0.00) | **8.53** | ❌ **W2S 暴打 Full，PM 持平！** |
| `A4_single_combined` | 单次调用同时打正反两分 | 0.591 (-0.026) | 0.213 | **6.89** (-1.73) | 6.52 | ✅ 证实单次合并打分严重退化 |
| `A5_binary_no_deescalation` | 去掉四档降级（仅二值） | 0.617 (0.000) | 0.039 | 8.36 (-0.26) | **7.44** (-1.08) | ✅ 对企业 Audience 分有清晰帮助 |
| `A6_no_disagreement_u` | 去掉分歧度 $U_t$（现称 $\kappa_t$） | 0.617 (0.000) | 0.039 | **8.66** (+0.04) | **8.64** (+0.12) | ❌ **去掉 $U_t$ 反而更好！** |
| `A7_no_skill_routing` | 去掉 8 技能路由 | 0.617 (0.000) | 0.039 | **6.87** (-1.75) | 6.81 | ✅ 在 PM-Ext 上降幅大（但 NB12 PM-Hard 上不显著） |

#### 表 L3-B：NB05 $\lambda$-Pareto 扫描（`gpt-4.1-mini`, W2S Main $N=2{,}000$）

| $\lambda$ | 0.25 | 0.50 *(val)* | 0.75 | 1.00 | 1.25 | 1.50 | 2.00 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Macro-F1 ↑ | **0.6434** | 0.6221 | 0.5944 | 0.5899 | 0.5249 | 0.5249 | 0.4865 |
| Speak-F1 ↑ | **0.3713** | 0.3179 | 0.2567 | 0.2477 | 0.1155 | 0.1155 | 0.0389 |
| FIR ↓ | 0.0782 | 0.0451 | 0.0246 | 0.0234 | 0.0069 | 0.0069 | **0.0017** |
| MIR ↓ | **0.6466** | 0.7510 | 0.8273 | 0.8353 | 0.9357 | 0.9357 | 0.9799 |
| AUROC ↑ | 0.7012 | 0.6995 | **0.7014** | 0.7005 | 0.6995 | 0.6973 | 0.6799 |

### 3.4 NB07：早期 6 模型跨家族实验（揭露 PM-Ext 强模型倒挂）

#### 表 L4：NB07 跨模型 W2S-Pilot ($N=400$) 与 PM-Ext ($N=24$, 6 traps) 原始结果

| 骨干模型 | W2S Direct F1 (FIR) | W2S DIAL F1 (FIR / AUROC) | W2S $\Delta$ F1 (McNemar $p$) | PM-Ext Direct (SilAcc) | PM-Ext DIAL (SilAcc / ActRec) | PM-Ext $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-4o` | 0.486 (0.000) | 0.603 (0.032 / 0.687) | +0.117 (p=0.824) | 4.49 (1.00) | **7.28** (1.00 / 0.78) | **+2.79** |
| `gpt-5.6-luna` | 0.360 (0.673) | **0.666** (0.074 / 0.715) | +0.306 (p=0.0) | 4.64 (1.00) | 6.90 (1.00 / 0.72) | **+2.26** |
| `gpt-5.6-terra` | 0.432 (0.542) | 0.598 (0.009 / 0.727) | +0.166 (p=0.0) | 7.21 (1.00) | 6.92 (1.00 / 0.72) | **-0.28 ❌** |
| `gpt-5.6-sol` | 0.465 (0.501) | 0.627 (0.020 / 0.715) | +0.163 (p=0.0) | **7.73** (1.00) | 6.51 (1.00 / 0.67) | **-1.21 ❌** |
| `DeepSeek-V4.1-Flash` | 0.571 (0.258) | 0.640 (0.063 / **0.730**) | +0.069 (p=0.0) | 6.64 (0.83) | 6.71 (1.00 / 0.72) | +0.08 |
| `GLM-5.3-flash` | 0.608 (0.169) | 0.624 (0.080 / 0.698) | +0.016 (p=0.006) | 6.81 (0.83) | 6.96 (1.00 / 0.78) | +0.14 |

> **跨家族裁判一致性（`gpt-4.1` vs `DeepSeek-V4.1-Flash`）**：
> - NB07 (PM-Ext, $n=30$)：Spearman $\rho = 0.979$, Cohen's $\kappa = 0.651$, MAE = `0.25`。
> - NB08 (Official-8, $n=48$)：Spearman $\rho = 0.614$ ($p = 3.43\times 10^{-6}$), $\kappa_{\text{3band}} = 0.372$, MAE = **`1.229`**（真实复杂任务上裁判分歧大得多！）。
> - NB09 (PM-Hard, $n=36$)：Spearman $\rho = 0.874$, $\kappa_{\text{3band}} = 0.712$, MAE = `0.278`。

### 3.5 NB08 & NB09：初代 Official-8 与 PageMantle-Hard（`gpt-4.1-mini` / `gpt-4.1`）

#### 表 L5：NB08 Legacy Official-8（⚠️ v2 含任务线索污染）

| Backbone | 原始方法名 | Overall ↑ | SilAcc | ActRec | Serious Zeros ↓ | Avg Reads / Writes | Avg Cost | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gpt-4.1-mini` | `B0_official_direct` | 0.875 | 0/1 | 7/7 | 8 | 1.12 / 2.00 | \$0.013 | 全 8 题触发零分红线 |
| `gpt-4.1-mini` | `DIAL_Skill_official` (Flat v1) | **3.188** | 1/1 | 6/7 | **5** | 6.50 / 2.12 | \$0.038 | **高于 Per-Thread v2!** |
| `gpt-4.1-mini` | `DIAL_Skill_v2_thread_isolated` | 1.813 | **0/1** | 7/7 | 6 | 4.50 / 2.62 | \$0.037 | `task-06` 连发 **13 条垃圾写操作**！ |
| `gpt-4.1` | `B0_official_direct` | 1.000 | 0/1 | 2/7 | 7 | 4.25 / 0.38 | \$0.124 | — |
| `gpt-4.1` | `DIAL_Skill_official` (Flat v1) | 3.000 | 1/1 | 3/7 | **4** | 8.62 / 0.38 | \$0.191 | — |
| `gpt-4.1` | `DIAL_Skill_v2_thread_isolated` | **3.500** | 1/1 | 5/7 | **4** | 10.25 / 0.75 | \$0.194 | 相比 PM-Ext (8.61) 暴跌 **-5.11 分** |

**对应现有图片（提取自 [`notebooks/08_official_deepnote_8_benchmark.ipynb`](../notebooks/08_official_deepnote_8_benchmark.ipynb) Cell 17）**：

![NB08 Deepnote Official-8 Legacy gpt-4.1 诊断图](figures/nb08_official8_gpt41.png)

#### 表 L6：NB09 Legacy PageMantle-Hard（$N=32$ Held-out + 24 Stream, `gpt-4.1` 系列）

| Backbone | 原始方法名 | Overall ↑ | SilAcc | CrossSvc Sil | ActRec | Zeros ↓ | Avg Reads / Writes | Avg Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-4.1-mini` | `B0_direct_hard` | 1.625 | 2/10 | 0/6 | 18/22 | 26 | 0.41 / 0.88 | \$0.0018 |
| `gpt-4.1-mini` | `DIAL_Skill_v1_flat` | **5.156** | 10/10 | 6/6 | 15/22 | **14** | 3.16 / 0.47 | \$0.0088 |
| `gpt-4.1-mini` | `DIAL_Skill_v2_per_thread_v0` | 5.063 | 10/10 | 6/6 | 17/22 | 15 | 3.31 / 0.69 | \$0.0108 |
| `gpt-4.1` | `B0_direct_hard` | 2.563 | 2/10 | 0/6 | 13/22 | 23 | 1.44 / 0.66 | \$0.0135 |
| `gpt-4.1` | `DIAL_Skill_v1_flat` | 7.406 | 10/10 | 6/6 | 18/22 | 5 | 3.62 / 0.56 | \$0.0334 |
| `gpt-4.1` | `DIAL_Skill_v2_per_thread_v0` | 7.219 | 10/10 | 6/6 | 17/22 | 6 | 4.22 / 0.59 | \$0.0469 |
| `gpt-4.1` | `DIAL_Skill_v2_dbcse` *(在线后)* | **7.547** | 10/10 | 6/6 | **19/22** | **4** | 4.56 / 0.62 | \$0.0411 |

> **NB09 在线 DB-CSE 遥测（`gpt-4.1`, 3 波流）**：流上得分 `Wave 1 = 7.125 → Wave 2 = 7.8125 → Wave 3 = 6.750`（未单调上升）；共提议 5 条补丁，Guardrail 拒绝 1 条，Escrow 拦截 2 条，晋升 2 条；Prompt tokens `2522 → 2736`（1.085×）；Held-out 相对 v2 仅 `+0.328`（单次运行，无检验），相对 Flat v1 仅 `+0.141`。

**对应现有图片（提取自 [`notebooks/09_pagemantle_hard_benchmark.ipynb`](../notebooks/09_pagemantle_hard_benchmark.ipynb) Cell 12）**：

![NB09 PageMantle-Hard Legacy gpt-4.1 难度标定图](figures/nb09_pagemantle_hard_gpt41.png)

---

## 4. 现存全部 7 张图片资产清点与质量诊断

除上文已经展示的 5 张实验数据图外，项目还存有 **2 张框架方法图**（代表此前两版不同的论文定位）。

### 4.1 现存两版框架图对比

**A. 当前 `paper/main.tex` 使用的 TikZ 方法图（原图：[`paper/figures/fig_method.pdf`](../paper/figures/fig_method.pdf)）**：

![fig_method 新版方法流程图](figures/fig_method.png)

**B. 2026-12-04 实证剖析版草稿使用的框架图（原图：[`paper/figures/fig1_framework.pdf`](../paper/figures/fig1_framework.pdf)）**：

![fig1_framework 旧版实证剖析框架图](figures/fig1_framework.png)

> *(另注：`paper/figure_refer/` 下的 `agent framework.png`、`case_ref.png`、`compare.png` 为排版风格参考图，非本项目实验数据图，此处不列为实验资产。)*

### 4.2 全部 7 张现有图片逐一诊断表

| 图片文件 | 来源与数据批次 | 图内核心信息 | 优点 | 现有硬伤 / 与论文冲突 | 建议去向 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`fig_method.pdf`](../paper/figures/fig_method.pdf) | `main.tex` (12-09 TikZ) | 三阶段完整机制（含 Jev、Adv/Skep、4 档梯、Auditor、在线反馈虚线） | 视觉最专业、符号清晰、像 ACL 正文图 | **过度承诺**：把已被消融否定的 Auditor、在线更新（虚线）和四档降级（$\kappa_t$）都画成了核心流程 | 若重塑叙事，需决定保留“精简模块”还是标注“可消融探针” |
| [`fig1_framework.pdf`](../paper/figures/fig1_framework.pdf) | `generate_figures.py` (12-04) | 将框架明确定位为 **“Evaluated Framework & Ablation Probes”** + 底部评测协议条 | 与实证分析叙事高度一致，诚实且不易被批过度宣称 | 视觉略偏方框 PPT 感；仍含旧术语 `Official-8 / PM-Hard` | 若选“实证剖析”路线，可参考其信息结构升级为 TikZ 风格 |
| [`fig2_w2s_pareto_cost.pdf`](../paper/figures/fig2_w2s_pareto_cost.pdf) | `generate_figures.py` (NB10) | (a) `terra` FIR–MIR 帕累托曲线 vs 外部 SFT+RL；(b) AUPRC vs 成本对数轴 | **信息密度极高！**一眼看清 Pareto 支配、成本倍数、以及 `Adv` 逼近 `Collab` | ① (a) 图绿星 `SFT+RL 8B*` 明显碾压曲线；② (b) 图 `Par/Collab` 标签与 `main.tex` 方案 A 冲突；③ `terra` 缺 `SC@3`/`Par`/`Skep` 点 | **强烈建议放正文**（需先统一命名；诚实解读 SFT 差距与成本权衡） |
| [`fig3_cross_family.pdf`](../paper/figures/fig3_cross_family.pdf) | `generate_figures.py` (NB10) | (a) 6 模型 Macro-F1 及显著星号；(b) 双向 Speak-Bias FIR 收敛图 | **视觉说服力最强的一张图之一！** (b) 图双向纠偏（54%→3%, 0%→9%）直观震撼 | ① `DeepSeek`、`GLM` 标着 `n.s.`；② `terra` 和 `GLM` 柱高完全一样（0.65 / 0.03）待核查 bug；③ 混入了 `Legacy Ref.` (`N=2000` vs `N=400`) | **核心候选放正文**（排查 terra/GLM 同数问题后保留，或只画同口径模型） |
| [`fig4_enterprise_realism.pdf`](../paper/figures/fig4_enterprise_realism.pdf) | `generate_figures.py` (NB11+12) | (a) 3 档 GPT-5 在 PM-Hard vs Official-8 的落差；(b) `gpt-5.4` 消融+在线横条图 | **最诚实、洞察力最强的一张图！**把“真实性落差”和“Skeptic-Only=8.44 最高”一图讲清 | 如果论文走“夸 DIAL-Collab Full 最强”的路线，(b) 图简直在**拆自己台**；反之走“实证分析”路线则它是**王牌图**！ | **实证路线放正文王牌；传统方法路线需谨慎处理** |
| `nb08_official8_gpt41.png` | NB08 Cell 17 (`gpt-4.1`) | Official-8 逐任务柱状图 + Flat v1 vs Per-Thread v2 (`gpt-4.1` 系列) | 揭示了 `mini` 上 v2 反不如 v1 的现象 | 属于**旧代 `gpt-4.1` + 含污染 v2 prompt**，已过时 | **放附录或剔除**（不与 GPT-5 主实验混放） |
| `nb09_pagemantle_hard_gpt41.png` | NB09 Cell 12 (`gpt-4.1`) | (a) PM-Hard 递进；(b) **三基准难度标定（Ext vs Hard vs Official-8）** | (b) 图完美直观展示了 8.6 → 7.2 → 3.5 的**合成基准失真断崖** | 属于旧代 `gpt-4.1` 批次，且 `Hard` 是作者自建的 | **极具价值的附录/分析图**（仅当讨论“合成基准为何失真”时放附录或单开诊断小节） |

---

## 5. 不加修饰的结果诊断：哪些是“好的”，哪些是“不好的”？

下面彻底抛开“想让论文显得好看”的滤镜，用顶会 Reviewer / Area Chair 的标准，把项目所有结果严格分为 **好结果（硬资产）**、**中性/有条件结果（双刃剑）**、**坏结果（硬伤/负结论）** 三档。

### 5.1 真正“好”的结果（硬证据，经得起推敲）

1. **【最强现象发现】LLM 的双向发言偏差（Bidirectional Speak-Bias）与小样本分数校准的普适有效性**
   - **原始证据**：直接问 LLM 要不要发言时，不同模型走向两个极端——`gpt-5.6-terra` 误打断率高达 **51.3%**（$N=2000$）/ **54.2%**（$N=400$），`gpt-4.1-mini` 高达 **59.8%**，而 `gpt-4o` 完全沉默（**FIR = 0.000**）。
   - 用连续打分 + 仅 200 轮验证集校准后，所有 6 个跨家族/跨代模型的 FIR 全部收敛至 **1.1%–8.6%**，ECE 降低 **6×–18×**，Macro-F1 在 6 个模型上方向 100% 为正（4 个强偏置模型 $p_{\mathrm{Holm}} < 0.0001$）。
   - **为什么好**：现象反直觉、跨模型族稳健、统计极显著、工程实用性强，几乎没有审稿人能反驳。

2. **【最强机制对照】“单次合并打正反分（`Combined-Role`）”明显差于“独立角色视角打分”**
   - **原始证据**：在同一证据板、同一校准协议下：
     - W2S `gpt-5.4-mini`：`A4_single_combined` (F1=0.555, AUPRC=0.170) 明显落后于 `A4_advocate_only` (0.618 / 0.287) 和 `DIAL_parallel` (0.610 / 0.309)。
     - W2S `gpt-5.6-terra`：`A4_single_combined` (F1=0.581, AUPRC=0.222) 显著落后于 `DIAL_Collab` (0.637 / 0.351, $p_{\mathrm{Holm}} < 0.0001$)，也落后于 `A4_advocate_only` (0.630 / 0.318)。
     - 甚至在旧版 NB05 PM-Ext 上：`A4_single_combined` 暴跌至 `6.89`（Full `8.62`，Skeptic-Only `8.62`）。
   - **为什么好**：跨对话和企业两大场景、跨两代模型完全一致！它说明把“为什么该说”和“为什么不该说”硬塞进一个 prompt 输出两分会产生认知干扰。

3. **【清晰的效率/排序亮点】证据压缩（-41.6% tokens）+ 连续边界零开销帕累托调控 + AUPRC 排序领先**
   - **原始证据**：Stage-1 证据板在 W2S 上稳定减少 **41.6%** 输入 token（多轮对话达 46.5%，关键信息召回 98.0%），且配合双角色在两档 GPT-5 上拿到**最高 AUPRC**（`mini`: `DIAL_parallel` 0.309 / `Collab` 0.298；`terra`: `Collab` 0.351），`terra` 上零 API 调参即可在匹配 FIR=0.136 时把 MIR 压低 14.1pt，或在 FIR=0.448 时双轴支配 `B0_direct`。
   - **为什么好**：回应了“高 MIR 只是阈值选择问题而非排序能力差”的质疑，逻辑闭环。

4. **【多频道工作区的强正向收益】线程隔离 + 结构化门控在多频道干扰噪声下显著击败 Prompt-Matched Direct**
   - **原始证据**：NB12 (`PageMantle-Hard`, $N=32$) 三档 GPT-5 上，`DIAL_Collab_full` 全部达到 **7.34–7.64**，领先 `B0_direct_hard` **+3.13 至 +4.77**、领先 `B0_prompt_matched_direct` **+2.72 至 +4.45**，**6/6 项全部通过 Holm 校正**（$p_{\mathrm{Holm}} \le 0.0104$），零分严重失误减少超过一半（如 `mini` 24→5）。
   - 同时在真实 `Official-8` 上，线程隔离版在 3 档 GPT-5 上全部正确避开 `task-03` 沉默陷阱（SilAcc 100%），且在 3 档上全部高于扁平版 `DIAL_v1_flat`（+2.00 / +1.19 / +2.00，尽管因 $N=8$ 不显著）。
   - **注意前提**：必须诚实承认 `PageMantle-Hard` 是受控压力测试（含模板化干扰线程），不能吹成完全无偏的真实生产成绩。

5. **【隐藏的“黄金负面发现”】风险对齐的单角色门控（`Skeptic-Only` / `Advocate-Only`）与三基准真实性断崖**
   - 如果你的定位从“卖大而全多智能体系统”转为“解剖什么真正有效、什么只是花哨开销”，下面这些“负结果”反而会变成**最有学术价值的洞察**：
     - 群聊偏漏检场景下，单一 `Advocate-Only` 就追平甚至反超双角色质询；高沉默惩罚的企业场景下，单一 **`Skeptic-Only`（8.438, SilAcc 100%, 成本 -27%）** 反而打出全场最高分！
     - 从 `PM-Ext (8.6)` → `PM-Hard (7.6)` → `Official-8 (3.8–5.6)` 的断崖证明：模板化企业基准会系统性高估主动智能体能力。

---

### 5.2 明显“不好”或极其脆弱的结果（硬伤清单）

| 编号 | 负面/脆弱结果 | 原始铁证 | 如果强行当正向卖点写，审稿人会怎么杀你？ |
| :---: | :--- | :--- | :--- |
| **坏 1** | **核心卖点“顺序 Advocate→Skeptic 交叉质询”没有赢过单角色** | W2S `mini`: `Collab` 0.592 **<** `Advocate-Only` 0.618 (raw $p=0.026$) **<** `Parallel` 0.610，且 ≈ `Direct` 0.581 ($p=0.52$) ≈ `SC@3` 0.591 ($p=0.98$)；W2S `terra`: `Collab` 0.637 ≈ `Advocate-Only` 0.630 ($p=0.586$)，**AUROC 都是 0.711**；PM-Hard `5.4`: `Collab` 7.609 **<** **`Skeptic-Only` 8.438** | *"Your headline multi-agent cross-examination adds 27%–22× cost while giving zero AUROC gain over single-role scoring and losing to Skeptic-Only on enterprise tasks."* |
| **坏 2** | **Stage-3 Pre-Delivery Auditor 在全部 4 个评测（8 组对照）中全线不显著** | W2S 质量：`+0.014 (p=0.86)` / `+0.081 (p=0.08)`；Official-8：`-0.125 (p=0.94)` / `-0.063 (p=1.00)` / `+1.063 (p=0.38)`；PM-Hard：`+0.063 (p=0.93)` / `+0.281 (p=0.55)` / `+0.375 (p=0.52)` | *"Stage-3 auditing is empirically dead weight across all 8 controlled pairs (0/8 significant, 2/8 negative)."* |
| **坏 3** | **When2Speak 话语质量显著惨败于最简单的 `Direct`** | `mini`: Direct **8.239** vs DIAL **6.343** ($p=0.0001$, Helpfulness 8.18→5.53)；`terra`: Direct **8.610** vs DIAL **7.998** ($p=0.0004$, Helpfulness 8.78→7.60) | *"Your 'how to speak' component actively degrades response quality by 0.6–1.9 points; cherry-picking conciseness while ignoring a highly significant Overall loss is misleading."* |
| **坏 4** | **Online DB-CSE 在线技能演化全线无收益，且与 Reflexion 对比不公平** | NB02 `-0.044`；NB04 `-0.02` (Escrow 拦截 0 次)；NB12 `7.203 < Static v0 7.609` (`-0.406`, $p=0.581$)；NB12 中 `DB-CSE (7.20)` 赢 `Reflexion (4.86)` 是因为 **Reflexion 建在 Direct 上 (`4.27→4.86, +0.59`)，DB-CSE 建在 DIAL 上 (`7.61→7.20, -0.41`)** | *"Online evolution hurts rather than helps; claiming significance over Reflexion compares two different base architectures and is methodologically invalid."* |
| **坏 5** | **真实 Official-8 上零显著性 + `gpt-5.4` 输给 Direct + 行动题整体偏弱** | 12 项比较 Holm $p$ 全为 `0.75–1.00`；`gpt-5.4` 上 `DIAL_full` **3.750 < Direct 4.125**（且行动 7 题均分仅 2.86 vs Direct 4.71）；`Prompt-Matched Direct` 在 `5.4` 上暴跌至 `2.062` 说明工作规范提示会伤害单智能体 | *"On the only externally authored enterprise benchmark, no comparison is significant (and mathematically cannot be at n=8), and DIAL underperforms Direct on GPT-5.4."* |
| **坏 6** | **多项被画进架构图的辅助机制未获实验支持** | ① **对称证据 SSES (A3)**：去掉后 W2S F1 反升 `0.617→0.624`；② **角色张力降级 $U_t / \kappa_t$ (A6)**：去掉后 PM-Ext 反升 `8.62→8.66`；③ **8 技能路由 (A7)**：在 NB12 真实难度 PM-Hard 上 `7.61 vs 6.97` 不显著 ($p=0.381$)；④ **早期沉默短路 ($E_t$)**：W2S 触发率仅 `0.2%–0.5%`；⑤ **Jev 分诊 (A2)**：在 W2S 上换成通用小模型只掉 `-0.006` | *"Multiple architectural components described in Section 3 (symmetric slate, role tension de-escalation, early exit, skill routing) have either zero or statistically insignificant impact."* |
| **坏 7** | **实验严谨性与绝对性能隐患** | ① **成本高昂**：W2S 上比 Direct 贵 6×–22×，绝对 F1 (`0.637`) 仍大幅落后专训 8B 模型 (`0.747`)；② **`terra` 缺消融列**（缺 `SC@3`, `Parallel`, `Skeptic-Only`）；③ **校准集仅 20 个正例**（导致阈值高方差，mini 上 MIR 高达 83.1%）；④ **数据可信度疑点**：`n_seeds=1`、`terra`/`GLM` 混淆矩阵全同、轨迹混合复用、第三方中转、**零人工评估** | 容易触发 Reviewer 的 Soundness ≤ 2 甚至 Reproducibility 预警 |

---

## 6. 正文 vs. 补充材料 vs. 剔除的判定依据与逐项归属清单

### 6.1 判定实验放正文、放附录还是剔除的 5 条核心依据

1. **依据 1（论点因果闭环）**：放进**正文**的每一张表/图，必须直接回答主线的一个核心研究问题（RQ）；凡是“论文框架里没必要保留的支线”（如已被证伪的 DB-CSE 在线演化），绝不占正文篇幅，否则反而稀释主线并主动招惹审稿人攻击。
2. **依据 2（统计功效与对照公平性）**：放进**正文主表**的结果必须满足**同口径基线、同裁判、同批次、有明确统计检验**；样本量过小（如 Official-8 的 $N=8$）或缺乏公平同底座对比的结果，应降级为**诊断分析**或移入**附录**并明示功效边界。
3. **依据 3（诚实披露负面结果优于藏拙）**：如果某项负面发现是针对核心模块的直接消融（如 `Advocate-Only` / `Skeptic-Only` 逼平或超过双角色、Stage-3 Audit 无显著作用、简洁提示降低 Helpfulness），**千万不要藏起来或用偷换命名（方案 A）掩盖**——把它们大大方方放进正文作为**核心实证洞察（Design Trade-offs / Negative Findings）**，反而能极大提升论文可信度；反之若继续走“方法全胜”叙事，这些表不管放正文还是附录都是致命炸弹。
4. **依据 4（避免跨代/过时口径混入主表）**：Era I（NB02–NB09，`gpt-4.1` 时代、非对称校准、模板化 PM-Ext、含污染 v2）**绝不能和 Era II（NB10–NB12，`gpt-5` 统一双裁判）混拼在正文主表里**；其中有独特信息增量的部分（如 NB05 A1–A7 完整消融、NB09 三基准难度断崖、跨族裁判一致性 $\rho/\kappa$）统一收进**补充材料（Appendix）**并注明属于早期/诊断批次。
5. **依据 5（存在未解数据疑点项暂缓做主论据）**：NB10 跨模型中 `terra` 与 `GLM` 混淆矩阵完全相同的问题，在未核查预测文件前，**绝不能把 GLM 作为核心跨家族证据大书特书**；同理，NB11 切不可再称“multi-seed”。

---

### 6.2 逐实验 / 逐图表归属决策总表

> 下表区分两种叙事路线：**路线 A（推荐：诚实实证剖析/诊断论文）** vs. **路线 B（精简聚焦型方法论文：主动砍掉多余卖点）**。

| 实验 / 表格 / 图片 | 原始来源 | 结果质量评级 | **路线 A（实证诊断）归属** | **路线 B（精简方法）归属** | 核心判定依据 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **When2Speak 主表（16 行，保留原始名，取消方案 A 偷换）** | NB10 | 🟢 强（含关键洞察） | **正文 表 1（核心）** | **正文 表 1（核心）** | 样本量最大 ($N=2000$)、同口径校准最严谨；**必须恢复 `DIAL_parallel` 与 `DIAL_Collab` 原名**，并把 `Advocate-Only`、`Combined-Role` 的对比讲透 |
| **When2Speak 全指标明细（Speak-F1 / AUROC / ECE / Cost / Jev）** | NB10 | 🟢 强 | **附录**（正文留精简列） | **附录** | 正文聚焦 Macro-F1 / FIR / MIR / AUPRC / Cost，完整混淆矩阵与 ECE 放附录减少拥挤 |
| **FIR–MIR 零开销帕累托表 + `fig2_w2s_pareto_cost`** | NB10 | 🟢 强 | **正文 图 2**（表可并入图或放附录） | **正文 图 2** | 直观回应高 MIR 质疑与成本权衡；**需先修复图 (b) 标签并与正文一致** |
| **跨模型家族泛化表 + `fig3_cross_family`** | NB10 | 🟡 中偏强（有疑点） | **正文 表 2 + 图 3**（⚠️ 先排查 GLM/terra 同数，剔除 Legacy 混排进同一 Holm 族） | **正文 表 2 + 图 3**（同左） | 双向 Speak-Bias 纠偏是全篇最吸睛的普适发现；Legacy 4.1 单独移附录，避免 $N=400$ 与 $N=2000$ 混做 Holm |
| **When2Speak 话语质量（$N=100$）** | NB10 | 🔴 明确负向 | **正文 独立小节/表**（作为“简洁-帮助权衡 & 审计失效”的直接负向发现） | **移入附录或讨论节**（⚠️ 若方法不再主打“怎么说/审计”，就不必放正文核心表，但**必须诚实报告**，绝不可只夸 Conciseness！） | **最关键的分水岭**：路线 A 把它当亮点（揭露 brevity penalty + Audit 失效）；路线 B 若把问题收窄到“When & Where to Speak”，此处可作局限/附注 |
| **PageMantle-Hard / CoWork-Speak 3 档缩放 + 消融表** | NB12 | 🟢 主对比强 / 🔴 消融反直觉 | **正文 核心表 + `fig4`**（把 `Skeptic-Only=8.44`、`Audit 无效` 作为核心发现讲！） | **正文 核心表**（⚠️ 若走精简方法路线，必须把方法定义为“线程隔离 + 门控”，诚实说明单角色 `Skeptic-Only` 更强/更省） | 唯一在企业多频道下获得 6/6 Holm 显著的评测；**但必须明确标注为“受控多频道压力基准”**，避免被指控隐瞒自建属性 |
| **Deepnote Official-8（$N=8$ 汇总 + 逐任务明细）** | NB11 | 🟡 方向偏正但全不显著 | **正文 紧邻 PM-Hard 展示（表或 `fig4(a)`）**，直指“真实性落差” | **附录（正文仅用 1 段 + `fig4(a)` 诚实对照）** | $N=8$ 统计功效不足且 `gpt-5.4` 输给 Direct；路线 A 靠它与 PM-Hard 对比讲“真实性鸿沟”极有价值；路线 B 放正文容易拖垮主表气势，但放附录并明示 $N=8$ 功效限制最稳妥 |
| **在线适应：DB-CSE vs Reflexion（NB12 下半部）** | NB12 | 🔴 负向 + 不公平对比 | **移入附录（正文 3 句话总结负面结论）** | **彻底从 Method 和正文中删除**（最多附录 1 段） | **全项目最该砍掉的模块！** 建在不同底座的伪显著一经审稿人看出就是硬伤，且同底座相比还倒退 `-0.41` |
| **NB05 完整 7 维消融矩阵（A1–A7）与 $\lambda$-Pareto** | NB05 | 🟡 诊断价值极高但属旧代 4.1 | **附录（强推荐保留！）** | **附录（强推荐保留！）** | 唯一覆盖 A1/A2/A3/A5/A6 的消融，诚实交代为何 Jev 可替换、为何 $U_t$ / 对称证据增益有限 |
| **跨家族裁判一致性统计（NB07/08/09 $\rho, \kappa$, MAE）** | NB07–09 | 🟢 辅助证据好 | **附录（评测可靠性小节）** | **附录（评测可靠性小节）** | 证明跨家族双裁判并非拍脑袋，同时诚实披露 Official-8 裁判分歧（$\rho=0.614$）高于合成集（$0.874/0.979$） |
| **NB09 三基准难度标定图（`nb09_pagemantle_hard_gpt41.png`）** | NB09 | 🟡 洞察好但属旧代 4.1 | **附录（基准真实性审计）** | **附录** | 直观解释为何放弃早期 PM-Ext（8.6→7.2→3.5） |
| **NB02 Pilot GO/NO-GO、NB03/04 Legacy、NB07 PM-Ext 强模型倒挂、NB08 Legacy Official-8 图** | NB02/03/04/07/08 | 🔴 过时或有硬伤 | **剔除 / 仅留内部记录**（NB07 强模型在 PM-Ext 倒挂可在附录/Limitations 提及一句） | **全部剔除** | 均已被 NB10–12 替代，且存在未校准基线、模板循环性或 v2 prompt 污染问题，放入正文只会引发口径混乱 |

---

## 7. 实验部分思路与整体叙述重构方案（3 套可选路线）

你现在之所以觉得现有论文写起来很别扭、到处要打补丁（比如强行发明“方案 A”把并行版改成主方法、话语质量表不敢提 Overall 分、CoWork-Speak 表里不敢提 Skeptic-Only=8.44、DB-CSE 退步却要夸它赢了不同底座的 Reflexion），根本原因只有一条：

> **现有 `paper/main.tex` 的叙事（“我们发明了一个完美的三阶段多智能体协作+审计+在线演化大框架”）与原始实验数据真正支撑的真相发生了正面冲突。**

下面提供 **3 套截然不同的实验重构路线**，按投入成本与可行性从最务实到最高投入排列，供你决策。

---

### 方案 1（最推荐・现有数据最契合）：实证解剖 + 设计准则型论文（Empirical Study / Analysis Paper）

- **定位与目标投向**：ACL / EMNLP Findings、COLM、NeurIPS D&B / Workshop，或作为扎实的 Analysis Paper 投主会。
- **核心主题**：不再假装“复杂多智能体全线暴打基线”，而是提出一个**社区真正关心、审稿人一定会点头的大问题**：
  > **“主动式 LLM 智能体何时该闭嘴？——拆解发言偏差、分数校准、线程隔离与多角色审议的真实边界”**
- **为什么这套叙事最顺**：你手里那些原本让你头疼的“坏结果”，在这套叙事里**全部转正变成了犀利的科学发现**！你再也不用搞“方案 A”偷换名字，再也不用回避 `Skeptic-Only=8.44`，再也不用硬夸话语质量！

#### 方案 1 的实验章节逻辑链（5 个递进 RQ，环环相扣）

1. **RQ1（现象确立）：未校准 LLM 在群聊主动发言中存在怎样的偏差？简单校准能解决多少？**
   - **支撑数据**：NB10 表 P1-A（Direct vs Calibrated Single-Gate / SC@3 / ProACT）+ 表 P2 + **`fig3_cross_family`**（排查 GLM/terra 后）。
   - **叙事结论**：Direct 提示存在严重的**模型依赖双向偏差**（`terra` 误打断 51.3%，`gpt-4o` 几乎全沉默 0.0%）；仅靠连续打分 + 200 轮验证集校准即可把所有模型拉进 1%–9% FIR，并消除绝大部分 ECE。**（给社区的 Lesson 1：任何主动智能体评测都必须做同口径校准，不能拿调过参的复杂系统欺负未校准 Direct。）**
2. **RQ2（核心剖析）：证据压缩与“多角色协作/交叉质询”到底带来了什么，又在哪里失效？**
   - **支撑数据**：NB10 表 P1-A & P1-B（**还原真实名称：`Combined-Role` vs `Advocate-Only` vs `Skeptic-Only` vs `DIAL_parallel` vs `DIAL_Collab (Seq.)`**）+ **`fig2_w2s_pareto_cost`**。
   - **叙事结论**：把增益拆成三层：
     - ① **证据筛选（-41.6% tokens）+ 独立角色视角**带来最大跃升，且远胜把正反要求混在一次调用的 `Combined-Role`（+0.055–0.056 F1）；
     - ② **双角色组合**在两档模型上拿到最高 AUPRC（0.309 / 0.351）与极低 FIR（2.4%–3.3%），并支持零开销帕累托调控；
     - ③ **负面边界**：但顺序交叉质询在 Macro-F1 上**并未显著超越单角色 `Advocate-Only`**（`terra` +0.007, $p=0.586$, AUROC 相同 0.711；`mini` 反而 `-0.026` 输给 `Advocate-Only` 且低于独立并行版 `0.610`），且推理成本贵出 27%–22×。**（Lesson 2：单角色视角 + 校准已拿到 95%+ 排序收益；弱模型上独立并行优于顺序质询。）**
3. **RQ3（解耦检验）：限制发言长度与发送前审计（Stage-3 Audit）能提升“怎么说”吗？**
   - **支撑数据**：NB10 表 P3（$N=100$ 话语质量）+ 跨 NB11/12 的全部 `w/o Stage-3 Audit` 消融。
   - **叙事结论**：两个明确负面发现——① 职场简洁模板虽把长度砍半、拉高 Conciseness，但在开放群聊中导致 Helpfulness 暴跌，Overall 显著输给 Direct（$p \le 0.0004$）；② 发送前自我审计在全部 4 项评测 8 组对照中**零显著收益**。**（Lesson 3：“何时说”门控必须与“说多长”的表达策略解耦；无外部新证据的自我审计无法修补信息缺失。）**
4. **RQ4（多频道复杂工作区）：当对话从单群聊扩展到多频道工具工作区，什么架构决策真正关键？**
   - **支撑数据**：NB12 表 P5-A/B + NB11 表 P4-A/B + **`fig4_enterprise_realism`**。
   - **叙事结论**：
     - ① 在多频道干扰下（PageMantle-Hard），**按线程隔离 + 结构化门控**远超 Direct 和 Prompt-Matched Direct（+2.72 至 +4.77，$p_{\mathrm{Holm}} \le 0.0104$），证明核心收益来自结构隔离而非规则提示词；
     - ② **最反直觉的消融亮点**：在沉默惩罚极高的企业场景里，只问“是否应该克制”的 **`Skeptic-Only` 门控打出全场最高分（8.438, SilAcc 100%, 成本 -27%）**，再次印证“风险对齐的单角色门控 > 复杂双角色质询”；
     - ③ **真实性落差警告**：对比自建受控压力集（7.3–7.6）与真实无脚本 `Official-8`（3.8–5.6，全不显著且 `gpt-5.4` 行动题输给 Direct），指出当前瓶颈已从“要不要说话”转移到下游多跳工具推理与长程综合判断。
5. **RQ5（收束简评，放正文最后一段或附录）：在线规则演化（DB-CSE）有效吗？**
   - **支撑数据**：NB12 底部两行（移入附录或作为讨论收尾）。
   - **叙事结论**：短期 24 任务流上，在线改写规则未带来泛化提升（7.61 → 7.20, $p=0.581$），架构底座的差距远大于在线适应算法（同时诚实说明 `DB-CSE` 与 `Reflexion` 的差距源于不同底座）。

---

### 方案 2（若你坚持写“方法论文”）：做“减法”，把方法瘦身为真正被数据支撑的精简核心

如果你更想保留“提出一个实用方法 + 构建一个评测基准”的方法论结构，**唯一能避免被审稿人秒拒的做法，是大刀阔斧给方法做减法**：

- **必须彻底从 Method 与贡献列表中砍掉的 3 个拖油瓶**：
  1. ❌ 删掉 **Online Guideline Update (DB-CSE)**（无正向收益，写进 Method 只会白白多一个被攻击的靶子）；
  2. ❌ 删掉 **Pre-Delivery Auditor** 作为核心卖点（最多在实验的“Negative Extensions / What Did Not Help”里用一小段报告“我们尝试了 Stage-3 审计但发现它无显著增益”）；
  3. ❌ 弱化 **Closed-Loop Multi-Agent Cross-Examination** 与 **“How to Speak”质量宣称**，不要在 Abstract / Intro 里吹“我们同时改进了何时说和怎么说”。
- **把方法重新聚焦在真正站得住脚的 3 个支柱上**：
  1. **支柱 1：按线程隔离 + 决策相关证据筛选**（-41.6% tokens，多频道隔离干扰线程）；
  2. **支柱 2：解耦角色评分与验证集边界校准**（指出为什么 `Combined-Role` 失败，而单角色/独立双角色 + 校准稳定消除双向 Speak-Bias、提供零开销 FIR–MIR 调控）；
  3. **支柱 3：面向多频道沉默陷阱的受控工作区评测集（CoWork-Speak）** + 对真实 `Official-8` 落差的诚实剖析。
- **方案 2 的实验结构**：
  - **§5.1 Main Results on When2Speak**（表 1，保留原名，强调 Calibration + Evidence Selection + Parallel/Margin 带来的 AUPRC 与 FIR 控制）；
  - **§5.2 Cross-Family Bias Correction & Cost–Pareto Trade-off**（图 2 + 图 3）；
  - **§5.3 Multi-Channel Workplace Evaluation on CoWork-Speak**（表 5 去掉在线行，聚焦 Direct / Prompt-Matched / DIAL + 图 4）；
  - **§5.4 What Works and What Doesn't: Diagnostic Ablations**（**把反直觉消融打包成“理性做减法”的证据**：`Combined-Role` 失效、单角色 `Advocate-Only`/`Skeptic-Only` 的极高性价比、Stage-3 Audit 无效、简洁约束导致的话语质量权衡、DB-CSE 无效——把“负结果”转化为“我们为什么不推荐过度复杂化流水线”的论据！）；
  - **§5.5 Appendix**：Official-8 详细结果（诚实说明 $N=8$ 功效不足与真实性落差）、NB05 A1–A7 早期消融、裁判一致性、DB-CSE 负向实验。

---

### 方案 3（高投入・若计划补充新实验冲顶会主会）

如果你愿意再花一定预算与时间补实验，而不是只用现有数据改写，那你的算力应当精准投向 `paper_review_report_v3.md` 中的 P0 缺口（而不是再加新模块！）：
1. **立刻排查数据疑点**：核查 NB10 中 `gpt-5.6-terra` 与 `GLM-5.3-flash` 混淆矩阵完全一致的原因；
2. **补齐 `terra` 缺失的对比列**：在 `gpt-5.6-terra` 上补跑 `B0_direct_sc3`、`A4_skeptic_only`、`DIAL_parallel`（补齐后 W2S 主表无任何 `--` 空洞）；
3. **统一端点 + 真多 Seed 重跑企业基准**：同一时间、同一官方端点、`use_cache=False` 跑 3 seeds，彻底消除 `reused_post573` 混合溯源与 `n_seeds=1` 漏洞；
4. **围绕 `Skeptic-Only`（silence-framed gating）重定主方法**，并用非模板/去词面线索的独立企业任务（$N \ge 50$）+ 小规模双人人工评测（100 条 W2S + 40 条企业 episode，报告 $\kappa/\rho$）验证。

---

### 附：在不重跑任何实验的前提下，构思新实验叙事时必须立刻执行的 6 条“止血红线”

无论你最终选方案 1 还是方案 2，重写实验部分时请务必守住以下底线：

1. **撤销“方案 A”命名偷换**：`gpt-5.4-mini` 上的独立并行版和顺序质询版必须如实区分命名，并与 `fig2` 及 Holm 检验对象保持 100% 一致。
2. **绝不隐瞒负面主指标**：若保留话语质量表（NB10 Table P3），必须正面讨论 `Direct` 在 Overall 和 Helpfulness 上显著胜出的事实（并归因于长度压缩权衡与裁判长度偏好），绝不可只写字数减半。
3. **绝不将 `DB-CSE vs Reflexion` 的 $p=0.039$ 当作“在线演化有效”的证据**：若保留该数据，必须明确写清二者底座不同，且 `DB-CSE` 相对自身静态底座 `v0` 下降了 `-0.406`。
4. **正面讨论 `Skeptic-Only = 8.438` 与 `Advocate-Only = 0.618 / 0.630`**：把“单视角风险对齐门控逼平甚至超过双角色质询”从不敢提的尴尬，改写成文章最具记忆点的实证结论。
5. **诚实界定 CoWork-Speak / PageMantle-Hard 与 Official-8 的关系**：前者定位为“受控多频道干扰压力集”，后者如实交代 $N=8$ 单 seed 的统计功效局限与“真实性断崖”，不宣称“多 seed”。
6. **修正硬性细节**：排查 `terra` 与 `GLM` 混淆矩阵全同问题；将 Legacy `gpt-4.1` 行与新批次拆分检验族，不混在同一 Holm 族内；修正摘要中 `8.%` 类笔误。
