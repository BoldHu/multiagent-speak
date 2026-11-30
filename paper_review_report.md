# DIAL-Skill（`when2speak`）审稿报告与修改方案

> 审稿视角：NeurIPS / ICLR / ACL 主会 Area Chair + Reviewer。只看论文，不考虑工程投入。
> 审阅范围：`docs/` 三份设计文档、`src/dial_skill/` 全部核心代码、`notebooks/00–09` 的**全部已保存输出**（所有数字均取自 notebook 输出，没有重新调用 API）。

---

## 0. 结论先行（TL;DR）

| 项目 | 评价 |
| :--- | :--- |
| **按现状投稿的预期结果** | 顶会主会 **Reject（3/10）**；ACL/EMNLP Findings 也偏 **Weak Reject（4/10）** |
| **最主要的问题** | ① 自建基准和方法是一起设计的，存在循环性：PageMantle-Ext 上 8.6 分，到真实 Official-8 只剩 1.8–3.5 分；② 核心卖点"Advocate–Skeptic 双视角"被作者自己的消融推翻（只用 Skeptic ≥ 完整方法）；③ DB-CSE 在线进化没有可测到的收益；④ 基线偏弱、不公平（Direct 几乎不调工具，也没有做阈值校准）；⑤ 统计功效不够（n=8 / n=32、单次运行、没有配对检验）。 |
| **值得保留的部分** | ① 显式门控在 8 个骨干模型上都显著降低了误打扰率（FIR），W2S Macro-F1 一致提升；② "决策门控 + 技能路由"在工具型企业环境中有很大增益（A7 / single-combined 消融掉 1.7 分）；③ **一个很有价值的意外发现：只用"该不该保持沉默"的 Skeptic 框架打分，效果就不比双视角差**；④ 合成基准和真实基准之间的难度鸿沟（Ext 8.6 → Official 1.8–3.5）本身就是对社区有用的结论。 |
| **能不能发** | **能，但要重新定位。** 把"四重创新的大系统"改写成"**沉默框架的显式门控 + 技能化执行**，配合真实基准上的诚实评测"。按第 7 节补齐 P0 实验（API 估计 **\$25–45**）后，冲 ACL/EMNLP 主会或 Findings 有现实可能；冲 NeurIPS/ICLR 主会还需要 P1 实验，并把方法论故事讲得更硬。 |

---

## 1. 论文声称的贡献 vs. 现有证据

| # | 声称的贡献（来自 `TECHNICAL_DESIGN.md`） | 现有证据 | 支持度 |
| :---: | :--- | :--- | :---: |
| C1 | Jev System-1 决策变化分诊 + SSES，压缩 40–70% token 且不丢关键信息 | W2S token 降 41.6%；A1（去掉分诊）F1 0.617→0.590，PM 8.62→8.29；**A2 换成 Luna 分诊 F1=0.611，几乎一样**；短路率只有 0.5%；PM 上 token 反而 **+77%** | ⚠️ 弱支持（贡献小，而且 Jev 可以替换） |
| C2 | 对称证据上的 Advocate/Skeptic 对抗边际门控 | **A4 skeptic-only：W2S F1 0.665 > 完整 0.617；PM 8.62 = 完整 8.62**；advocate-only W2S 0.637 > 完整；A3 非对称证据：0.624 ≥ 完整、PM 8.59 ≈ 8.62；pilot 分量 AUROC：adv 0.662 / −skep 0.679 / margin 0.673 | ❌ **被自己的消融推翻** |
| C3 | 四档去升级（DM/Thread/Channel）+ $U_t$ 分歧去升级 | A5（二值）PM 8.36 vs 8.62，Aud 7.44 vs 8.52（有一定支持）；**A6（去掉 $U_t$）8.66 > 完整 8.62**；DIAL 在 PM 上几乎总输出 `THREAD_BRIEF`；ideal_tier 是 category 的确定性函数 | ⚠️ 档位有点用，$U_t$ 无效，而且评测本身是循环的 |
| C4 | 适用性优先的 8 技能双边界契约 | A7（去技能路由）PM 8.62→6.87；single_combined 6.89 | ✅ 在 PM-Ext 上很强，**但只在循环基准上测过** |
| C5 | DB-CSE 在线双边界反事实进化（Escrow + O(1)） | PM-Ext：v0 8.61 → 进化后 8.59（无 Escrow 8.60），Escrow 拦截 0 次；pilot −0.04；PM-Hard：7.22→7.55（n=32，单次运行，只晋升了 2 个补丁）；token 2522→2859，Reflexion 2522→2987（差别不大） | ❌ 没有证明有收益 |
| C6 | 跨模型泛化 | W2S：8 个模型全部提升（+0.016 ~ +0.306）✅；PM-Ext：**gpt-5.6-terra −0.28，gpt-5.6-sol −1.21**，DeepSeek/GLM 只有 +0.08/+0.14 | ⚠️ 只对"决策门控"成立，对整个 pipeline 不成立 |
| C7 | 在真实 Deepnote Official-8 上优于基线 | gpt-4.1：Direct 1.00 → v1 3.00 → v2 3.50；gpt-4.1-mini：0.875 → **v1 3.19 → v2 1.81**；n=8，单次运行，自己复现的 judge | ⚠️ 方向是对的，但统计上站不住 |

---

## 2. 致命 / 重大问题（Major Issues）

### M1. 基准循环性：自建 PageMantle-Ext 的分数不能当主证据【致命】

**证据**

1. **任务是模板生成的**：[build_pagemantle_ext.py](file:///d:/python_project/when2speak/src/dial_skill/benchmarks/build_pagemantle_ext.py#L133-L233) 里所有 INTERVENE 任务共用同一组 5 句话（"I think `X` is already closed…", "Wait, is that actually what the source record says?"…）；4 类沉默陷阱各对应一套固定台词（"Let's explicitly defer this until Friday's release retrospective offline."）。之后虽然用 gpt-4.1 做了润色，但结构是一样的。
2. **方法的 Skeptic prompt 直接写了陷阱类型**：[templates.py](file:///d:/python_project/when2speak/src/dial_skill/prompts/templates.py#L64-L73) 写着"repeat what a teammate already resolved, interrupt an explicit deferral or casual brainstorming flow, … scope/privacy boundary"，和合成器的 4 类 `trap_type`（[templates.py L560](file:///d:/python_project/when2speak/src/dial_skill/prompts/templates.py#L560)）**一一对应**。
3. **ideal_tier 是 category 的确定性函数**（`_CATEGORY_IDEAL_TIERS`：find/explain/analyze/decide → THREAD_BRIEF …），而 Skill Card 的 `default_tier` 基本都是 `THREAD_BRIEF`。"Channel Match / Audience"的优势有相当一部分来自先验对齐，并不是真正的推理能力。
4. **同一个模型族既出题、又答题、又打分**：gpt-4.1 负责润色任务、做 executor（Terra），还做主 judge。这是典型的 self-preference 风险。
5. **难度鸿沟本身就是铁证**：同样的方法，PM-Ext 8.32/8.61，真实 Official-8 只有 1.81/3.50；Direct 7.49 → 0.875。PM-Ext 中的 "`pm_official_8`" 也**不是**真实 Official-8（notebook 02 里 pm_official_0x 的打分都在 7.8–9.6）。
6. **天花板效应**：PM-Ext 上几乎所有方法的 SilAcc 都是 1.00，区分度主要来自 action 和 audience。

**审稿人会怎么写**：*"The main enterprise results are obtained on a benchmark constructed by the authors with templates whose trap types are explicitly encoded in the proposed method's prompt; generator, executor and judge share the same model family. The 5× score collapse on the real benchmark confirms the concern."*

**修改建议**
- PM-Ext **降级到附录**，定位为"合成 sanity check / 诊断集"，正文明确承认它的局限。
- 正文主证据改用 **Official-8（真实）+ PageMantle-Hard**，并做 M2 中的去污染处理。
- 把"合成 vs 真实的难度鸿沟"写成一个**发现**（Finding）："templated proactive benchmarks overestimate agent quality by 4–6 points"。这一条反而能加分。
- 重命名：PM-Ext 中的 `pm_official_8` 改为 `pm_official_reconstructed_8` 或直接删掉，避免误导。

---

### M2. 对 Official-8 存在测试集过拟合（test-set contamination by design）【致命】

**证据**
- v2 的执行 prompt（[deepnote_official.py L1781-L1806](file:///d:/python_project/when2speak/src/dial_skill/benchmarks/deepnote_official.py#L1781-L1806)）里的规则和 Official-8 的 `important_mistakes` 逐条对应：
  - "non-production tests from production recovery" ↔ task-04（Verify：staging vs production）
  - "recurring calendar masters from single-date exceptions" ↔ task-07（Coordinate：改期）
  - "event counts from distinct users" + "MIXED-INTENT GUARD" ↔ task-08（Guard）
  - "completed past patches from open defects" ↔ task-05（Diagnose）
  - "already-settled decoy threads" ↔ task-03（Analyze-silence）
- notebook 09 自己写了 **"Official-8-Calibrated"**，PageMantle-Hard 是**看过 Official-8 失败案例之后**设计的；陷阱类型（cross-service resolved、decoy threads、mixed-intent guard）也和 v2 的规则同源。
- 就算这样，**v2 也没有稳定赢过 v1**：Official-8 mini 1.81 < v1 3.19；Hard mini 5.06 < v1 5.16；Hard gpt-4.1 7.22 < v1 7.41。

**审稿人会怎么写**：*"The v2 agent's prompt rules are paraphrases of the official tasks' `important_mistakes`. Official-8 can no longer be considered held-out."*

**修改建议**
- 论文里**只报告 v1（方法设计冻结时的版本）作为 Official-8 的主结果**。v2 要么删掉，要么明确标成"post-hoc, contaminated, for analysis only"。
- PageMantle-Hard 要如实说明构建动机：它是按 Official-8 的失败模式设计的，所以 Hard 上的结果衡量的是"in-distribution to Official failure modes"。
- 如果要保留 v2 的通用规则（"verify before affirming" 这类本身合理），必须证明它不靠任务特定线索：**把 v2 的规则直接加给 Direct（prompt-matched Direct）**，见 E1。

---

### M3. 基线弱且不公平【重大】

**证据**
1. **Direct 基线几乎不调工具**：PM-Hard 上 Direct 平均读调用 0.41（mini）/ 1.44（4.1）；Official-8 Direct 多数 episode `reads=0`。而 DIAL v1/v2 的 prompt 里有大段"先查证再发言"的规则。**现在无法区分增益来自架构还是来自 prompt 工程。**
2. **W2S 上只有 DIAL 做了阈值校准**：B1 single-LLM 用固定阈值 0.5（[single_gate.py L37](file:///d:/python_project/when2speak/src/dial_skill/baselines/single_gate.py#L37)），FIR=0.50；advocate-only / skeptic-only 消融也是固定 0.5（FIR 0.27/0.25）。**这些不校准都能在 F1 上超过校准后的 DIAL。**
3. **ProACT 复现是二值输出**（[proact.py L104-L110](file:///d:/python_project/when2speak/src/dial_skill/baselines/proact.py#L104-L110)），没法画 ROC 或做校准；AUROC 0.545 显得很弱，这会被质疑复现不忠实。
4. **更强的骨干会让收益反转**：notebook 07 中 gpt-5.6-terra Direct 7.21 > DIAL 6.92，gpt-5.6-sol Direct 7.73 > DIAL 6.51。审稿人一定会问："只对弱模型有效？"
5. **算力不匹配**：DIAL 每轮 ≥2–3 次 LLM 调用 + Jev，Direct 只有 1 次。缺少 compute-matched 基线（比如 Direct self-consistency@3）。
6. **成本统计失真**：notebook 02 里 Direct 的 `total_cost_usd = 0.0`（命中了缓存），这样的 cost 对比不能用。

**修改建议**：E1（prompt-matched Direct）、Z1（全部基线同口径校准）、E2（强骨干）、E6（compute-matched SC）。成本按 `use_cache=False` 的实测重算，或者统一用 token × 单价估算。

---

### M4. 核心卖点"双视角对抗门控"没有得到支持【重大】

**证据（全部来自 notebook 05 / 02）**

| 变体 | W2S Macro-F1 | W2S FIR | PM-Ext Overall |
| :--- | :---: | :---: | :---: |
| Full DIAL（校准） | 0.617 | 0.039 | 8.62 |
| A4 advocate-only（**未校准**） | 0.637 | 0.269 | 8.26 |
| A4 skeptic-only（**未校准**） | **0.665** | 0.253 | **8.62** |
| A4 single-combined（校准） | 0.591 | 0.213 | 6.89 |
| A3 asymmetric evidence | 0.624 | 0.040 | 8.59 |
| A6 no $U_t$ | 0.617 | 0.039 | 8.66 |

- skeptic-only 只需要一次调用，在两个基准上都 ≥ 完整方法。
- "对称证据（SHA 校验）"的消融 A3 没有任何负面效果，所以"消除选择性注意偏差"这个说法缺少证据。
- $U_t$ 去升级无效。

**换个角度，这里藏着论文真正的亮点**：*single-combined（一次调用、同时问正反）明显差，skeptic-only（一次调用、只问"为什么不该说"）却很强*。说明**问题的框架方式（silence-framed / cost-of-interruption framing）才是关键**，而不是"多智能体对抗"。这个发现简单、可复现、反直觉，适合作为新的核心 claim。下面 Z1 可以在**零成本**下验证它在 8 个骨干上是否成立，因为所有 DIAL 运行都已经存了 `skeptic_score`。

**修改建议**
- 主张从"Advocate–Skeptic 对抗"改成"**Silence-framed deliberative gating**"；Advocate 降为可选的辅助信号（在工具场景里给出 `unmitigated_loss` 和技能建议）。
- SHA-256 slate_hash 是工程实现细节，不是科学贡献，挪到附录。
- 如果 Z1 显示 skeptic-only（校准后）≥ DIAL，就坦率写进正文；这是诚实的发现，不是减分项。

---

### M5. DB-CSE 在线进化没有可证明的收益【重大】

**证据**
- PM-Ext：Static v0 8.61 → DB-CSE Full 8.59 / w/o Escrow 8.60；Escrow 拦截 **0** 次，所以"Escrow 防止回归"在这里完全没被测到。
- Pilot mini wave：−0.044。
- PM-Hard：v2 7.22 → DB-CSE 7.55（+0.33）；n=32，单次运行，只晋升了 2 个补丁，Escrow 拦截 2 次；而且 v1 flat 本身就有 7.41，所以相对 v1 只高 +0.14。
- Reflexion/AWM 只比了 **token 增长**，**没有比下游效果**（Reflexion/AWM 进化后没有在 held-out 上评测）。token 曲线：DB-CSE 2522→2859（×1.13），Reflexion 2522→2987（×1.18），差异很小，"O(1) vs O(T)"的说法撑不起来。
- O(1) cap 只是"每侧最多 5 条规则"，算不上方法贡献。

**修改建议（二选一）**
- **方案 A（推荐，省钱）**：DB-CSE 降为次要贡献或放到 Discussion/附录，写成"在线技能边界修订在真实难度基准上带来小幅、未达显著的收益"，并给出 Escrow 拦截案例的定性分析。
- **方案 B（保留为主贡献）**：必须做 E5（3 种流顺序 × held-out 重评 + Reflexion/AWM 的下游效果），并报告配对检验。预算约 \$15–20，而且有失败风险。

---

### M6. When2Speak 的绝对性能、校准和定位问题【重大】

**证据**
- DIAL F1 0.622（mini）/ 0.656（4.1），低于 When2Speak SFT 的 0.747；**MIR 0.751 / 0.618**，即漏掉 62–75% 的应发言时刻。设计文档自己定的目标是 MIR ≤ 0.30。
- 校准选出的 τ=0.70 正好是网格**上边界**（网格最大值就是 0.70），而且 θ_floor=0.30，实际规则等价于"adv ≥ 0.7 且 skep 较低"。校准没有收敛。
- 在测试集上，λ=0.25 的 F1 是 0.643，优于校准选出的 λ=0.5（0.622），说明 200 轮验证集方差很大。
- **ECE 0.48**，所以文中"calibrated"一词不成立（Jev 的"calibrated"同理）。
- Margin AUROC 始终在 0.69–0.73，pilot 自定的门槛是 ≥ 0.78。
- 对比口径不一致：自己用 2000 轮子集（跨模型用 400 轮 pilot），SFT/RL 参考值来自全量测试集；Pareto 图里的 SFT/RL 参考点（FIR 0.04/MIR 0.50 等）是手写常数，需要核实出处。

**修改建议**
- 定位从"超过 SFT"改成"**零训练、可调的 FIR–MIR 权衡**"：画出完整 FIR–MIR 曲线（扩展 τ 网格，零成本），和 SFT/RL 的点放在同一张图里，强调"在低 FIR 区间与 SFT 可比"（需要 Z3 验证）。
- 删掉所有"calibrated"措辞，或者补一个 isotonic/Platt 校准后的 ECE。
- 统一说明评测子集，并报告 2000 子集与全量测试的标签分布一致性。

---

### M7. 统计严谨性与评测可信度【重大】

**证据**
- Official-8：n=8，只有 1 个 silence 任务，单次运行，SilAcc 只能取 0 或 1，"silence accuracy 1.0"没有统计意义。
- PM-Hard：n=32，单次运行；**所有 PM 表都没有配对检验**。
- **McNemar 用错了地方**：gpt-4o 的 W2S F1 +0.117，但 p=0.82。原因是 Direct 几乎全判 silent（FIR=0），McNemar 检验的是准确率，不是 Macro-F1。应改为**配对 bootstrap 检验 ΔMacro-F1**。
- Official-8 的 judge 是自己复现的 `DeepnoteOfficialJudge`（gpt-4.1，2 pass）。官方 harness 要求两个不同的 judge 模型取平均；跨族一致性 **ρ=0.61、κ=0.37**，偏弱，所以和官方排行榜不可比。设计文档里的 "GPT-6 Luna = 6.38" 等排行榜数字不能出现在同一张表里。
- **人类评估没有做**：`human_calibration_30.csv` 已经导出但没有填写（notebook 06）。设计文档自定的 Paper-Ready #5 未达成。
- 多重比较：一张表里有 7 个消融 × 2 个基准，没有任何校正。

**修改建议**：Z2、E3、E4、E7。

---

### M8. "多智能体协作"的定位与新颖性【中等偏重】

- Advocate、Skeptic、Executor 都是**同一个 LLM 的不同角色 prompt**，彼此之间没有交互、协商或信息传递（是独立并行打分）。审稿人会认为这是 multi-perspective prompting，不是 multi-agent collaboration。
- 需要讨论并区分的相关工作（目前设计文档里缺失或只是一笔带过）：
  - 主动对话 / 何时发言：Inner Thoughts（Liu et al., 2025）、ProAgent / ProactiveBench、ProACT、When2Speak（arXiv:2605.05626）、多方对话 addressee/turn-taking 预测的经典工作。
  - 多智能体辩论 / 正反方评估：Du et al. 2023 (Multiagent Debate)、ChatEval、MAD (Liang et al.)、Devil's Advocate prompting。
  - 无训练的经验与技能进化：Reflexion、ExpeL、AWM、Dynamic Cheatsheet、ACE (Agentic Context Engineering)、GEPA / ProTeGi / OPRO（Escrow 很接近"带回归验证集的 prompt 优化"）。
- Jev 是专有闭源服务，A2 已经说明可以替换（0.611 vs 0.617）。论文应把 Jev 写成"可选的廉价分诊器"，避免审稿人以可复现性为由扣分。

**修改建议**：标题和摘要里去掉或弱化 "multi-agent collaboration"，改成 "deliberative gating" / "role-decomposed gating"。如果一定要保留多智能体叙事，至少加一个**有交互的变体**（Advocate 和 Skeptic 互看一轮再打分）作为对照；但根据 M4，大概率不会更好，不建议花钱。

---

## 3. 次要问题（Minor Issues）

1. **模型命名**：表里的 "Luna/Terra" 实际是 `gpt-4.1-mini` / `gpt-4.1`（preflight 中 gpt-6-luna、gpt-6.1-terra 都 probe 失败）。论文必须使用真实模型 ID 和日期版本号。
2. **匿名性**：notebook 里硬编码了 `https://github.com/BoldHu/multiagent-speak.git`，双盲投稿前需要换成 anonymous.4open.science 之类的匿名仓库。
3. **过度修辞**："Zero Hallucination"、"proving strict O(1)"、"bit-for-bit identical"、"fatal failure mode"这类措辞会招来反感，建议全部删除。
4. **PM 上 token "reduction" 是 −77%**（实际增加了），需要如实报告，或者在 PM 上不报这一项。
5. **Pilot GO/NO-GO 结论是 NO_GO**（3/5），但后续实验照常进行了。这一点不必写进论文，但说明当初的成功标准大多没有达到（见第 4 节）。
6. **短路机制（θ_skip）**在 W2S 上触发率只有 0.5%，基本没起作用。要么删掉，要么说明它是为长对话设计的、在 W2S（≤8 轮）上无法体现。
7. **A5/A6/A7 在 W2S 上与 Full 完全相同**（二值投影后本就等价），表里应写 "N/A" 而不是重复的数字，否则显得像凑数。
8. **跨模型 W2S 只跑了 400 轮 pilot 子集**，需要在表注里说明，并给出 CI。
9. `pm_official_8`（重建版）和真实 Official-8 名字太接近，容易被误解为结果造假。

---

## 4. 对照设计文档自定的 Paper-Ready 标准

| 自定标准（`TECHNICAL_DESIGN.md` §6） | 目标 | 实际 | 达成 |
| :--- | :--- | :--- | :---: |
| W2S Macro-F1 | ≥ 0.72 | 0.622 / 0.656 | ❌ |
| W2S FIR / MIR | ≤ 0.08 / ≤ 0.30 | 0.045 / **0.751** | ❌ |
| 超过 ProACT | +0.04 F1, p<0.01 | +0.093，p≈0 | ✅ |
| PM DIAL-Evolved (Luna) | ≥ 7.3 | 8.3（**循环基准**）；Official 1.8 | ⚠️ |
| DB-CSE 收益 | ≥ +0.4 | −0.02（Ext）/ +0.33（Hard） | ❌ |
| 消融清晰度 | ≥ 5/7 明确下降，含 A1/A3/A4/A5 | A3、A4 反向；A6 反向 | ❌ |
| 人类一致性 | ρ ≥ 0.75 | 未做 | ❌ |
| Margin AUROC | ≥ 0.78 | 0.69–0.73 | ❌ |

> 结论：按项目自己定的标准，目前**不满足投稿条件**。这也是为什么建议重新定位，而不是继续堆模块。

---

## 5. 建议的论文重定位

### 5.1 新的核心叙事（建议）

> **"Ask Why Not to Speak": Silence-Framed Deliberative Gating for Proactive Enterprise Agents**
> （备选：*Gate Before You Act: Decoupling When-to-Speak from How-to-Help in Tool-Grounded Group-Chat Agents*）

**贡献重写为 3 条（每条都要有对应的实验证据）**

1. **方法**：训练无关的 gate-then-act 框架。显式的沉默框架门控（silence-framed scoring + 验证集阈值校准）决定是否发言，技能化执行负责怎么帮。门控和执行解耦。
   - 证据：W2S 8 个骨干全部提升且 FIR 大幅下降；A7 / single-combined 消融；skeptic-only vs combined 的对比（Z1）。
2. **发现**：① "问为什么不该说"比"问该不该说"更有效（single-combined vs skeptic-only，跨 8 个骨干）；② 门控收益随骨干变强而减小（NB07），并给出机制解释（强模型自带克制）。
3. **评测**：真实 Official-8 + 去污染说明的 PageMantle-Hard，以及合成模板基准会把分数高估 4–6 分的**难度审计**。

DB-CSE 写成"**附加的、带回归保护的在线技能修订**，收益有限"放在 §6 Discussion 或附录（方案 A）。

### 5.2 内容取舍

| 处理 | 内容 |
| :--- | :--- |
| **正文保留** | W2S 主表（notebook 03）、跨模型 W2S（notebook 07）、Official-8 v1 结果、PM-Hard 主表（v1、Direct、prompt-matched Direct）、A7 / single-combined / skeptic-only 消融、难度审计表、FIR–MIR 曲线 |
| **降到附录** | PM-Ext 全部结果（含 notebook 04/05 的 PM 部分）、Jev 分诊（A1/A2）、四档去升级（A5）、DB-CSE（方案 A）、跨族 judge 一致性 |
| **删除或标为事后分析** | v2 per-thread（或明确标"post-hoc"）、$U_t$ 去升级（A6 反向）、SHA 对称证据叙事（A3 无效）、"calibrated"措辞、O(1) 证明、和官方排行榜数字放在一起比较 |

---

## 6. 预期审稿问题与回应准备

| 可能的审稿问题 | 现在能怎么答 | 需要的补充 |
| :--- | :--- | :--- |
| 收益是不是来自 prompt 工程，而不是架构？ | 答不了 | **E1** |
| 对前沿模型还有用吗？ | NB07 显示 PM-Ext 上反而下降 | **E2**，并诚实讨论 |
| 为什么只用 Skeptic 就够了？ | 有现象，没有解释 | **Z1** + 机制分析（分数分布、错误案例） |
| Official-8 是不是被调过？ | v2 确实被调过 | 只报 v1，加上 **E1**、**E3** |
| n=8 能说明什么？ | 说明不了 | **E3** 重复运行 + PM-Hard 补充 |
| judge 可靠吗？ | 跨族 κ=0.37（Official） | **E4** + **E7** 人类评估 |
| 和 SFT 比差很多，意义在哪？ | 零训练、可调 | **Z3** 的 FIR–MIR 曲线 |
| DB-CSE 真的有用吗？ | 没有证据 | 方案 A 降级，或 **E5** |

---

## 7. 实验计划（省钱优先）

> 原则：**能复用的结果全部保留**；只补"不补就会被拒"的实验。成本按 notebook 实测估算：Official-8 上 gpt-4.1 v2 约 \$0.19/episode，PM-Hard 上 gpt-4.1 约 \$0.03–0.05/task，judge 约 \$0.01–0.03/episode/pass。

### 7.1 直接保留，不重跑（\$0）

| 实验 | 来源 | 论文中的用途 |
| :--- | :--- | :--- |
| W2S main 2000 轮：B0/B1/B2/DIAL（mini、4.1） | notebook 03 | 主表 1 |
| W2S 跨模型 8 骨干（400 轮） | notebook 07 | 主表 2（注明是子集） |
| PM-Ext 预进化 / 进化 / 消融 | notebook 04/05 | 附录（合成诊断集） |
| Official-8 Direct/v1/v2 × 2 骨干 | notebook 08 | 主表 3（v1 为主，v2 标注事后） |
| PM-Hard 全部 7 行 | notebook 09 | 主表 4 |
| λ Pareto（7 个点） | notebook 05 | 和 Z3 合并成曲线 |
| 跨族 judge 一致性 | notebook 07/08/09 | 附录 |

### 7.2 零成本再分析（只读已有 JSONL，\$0）——**全部为 P0**

| ID | 内容 | 要回答的问题 |
| :---: | :--- | :--- |
| **Z1** | 用已存的 `advocate_score` / `skeptic_score`，在**验证集**上分别为 adv-only、skep-only、margin 校准阈值，再报告 main 2000 和 8 个骨干的结果（val 文件 `val_calib_dial*.jsonl`、`w2s_val_*.jsonl` 都已存在） | M4：沉默框架是不是关键 |
| **Z2** | 所有表格加 95% CI；W2S 用**配对 bootstrap 检验 ΔMacro-F1** 替代 McNemar；PM 用逐任务配对 Wilcoxon / permutation；多重比较做 Holm 校正 | M7 |
| **Z3** | 把 τ 网格扩展到 [−0.3, 1.0]，λ 扩展到 [0, 2]，画完整 FIR–MIR 曲线和 AUROC/AUPRC（DeLong 检验），和 SFT/RL 的点对比 | M6 |
| **Z4** | PM-Ext 平凡基线：始终 `THREAD_BRIEF` 的 channel match / audience 上限 | M1：量化先验对齐的贡献 |
| **Z5** | Official-8 / PM-Hard 错误分类：漏查证、错误信息、发错频道、漏发言、误发言，并按方法统计 | 支撑机制分析，替代空洞的说法 |
| **Z6** | 用 token 数 × 官方单价统一重算所有方法的成本（不依赖缓存命中） | M3-6 |

### 7.3 必要的低成本补充实验

| ID | 优先级 | 内容 | 规模 | 估计成本 | 不做的后果 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **E1** | **P0** | **Prompt-matched Direct**：Direct 的系统 prompt 加上 v1/v2 的"验证纪律"规则，工具预算相同 | PM-Hard 32 + Official-8 8，gpt-4.1 + mini | **\$5–7** | 无法证明增益来自架构，几乎一定被拒 |
| **E2** | **P0** | **前沿骨干**：gpt-5.6-terra（或 luna）上跑 Direct / prompt-matched Direct / v1 | PM-Hard 32 + Official-8 8 | **\$10–20** | "只对弱模型有效"的质疑无法回应 |
| **E8** | **P0** | **PM-Hard 上的关键消融**：A7（去技能路由）、single-combined、skeptic-only | gpt-4.1，32 × 3 | **\$5–8** | 最强的消融证据只在循环基准上 |
| **E7** | **P0** | **人类评估**：填写已导出的 30 条 CSV，再从 PM-Hard / Official-8 补 30 条，两位标注者 | 60 条 | **\$0**（人工约 2–3 小时） | judge 可信度无法回应 |
| **E3** | P1 | Official-8 重复 3 次（不同 seed，`use_cache=False`）：Direct、prompt-matched Direct、v1 | gpt-4.1，8 × 3 × 3 | **\$8–12** | n=8 单次运行的结论不可信 |
| **E4** | P1 | Official-8 用**官方 `evaluate_agent_run` prompt 原文 + 两个不同 judge 取平均**重新打分已存的 episode（不重跑 agent） | 48 + E1/E3 新增 | **\$3–5** | 和官方协议不一致 |
| **E6** | P2 | W2S compute-matched 基线：Direct self-consistency@3（mini）+ B1-LLM 验证集校准 | main 2000 | **\$3–5** | 算力公平性质疑 |
| **E5** | P2 | DB-CSE 方案 B：3 种流顺序 × held-out 重评，Reflexion/AWM 做下游评测 | PM-Hard | **\$15–20** | 只有保留 DB-CSE 为主贡献时才需要 |

**预算汇总**：P0 ≈ **\$20–35**；加上 P1 ≈ **\$31–52**；全部 ≈ **\$50–75**。

### 7.4 明确不建议做的

- ❌ 重跑 W2S 全量测试（21k 轮）：花费大，结论不会变。
- ❌ 继续扩大 PM-Ext，或在 PM-Ext 上继续调参：基准本身是循环的，再多结果也没有说服力。
- ❌ 再设计 v3 去冲 Official-8：会加重测试集污染。
- ❌ 再加新模块（交互式辩论、更多档位等）：现有消融已经说明模块越多不等于越好。

---

## 8. 建议的最终表格结构

| 表 / 图 | 内容 | 数据来源 |
| :--- | :--- | :--- |
| **Table 1** | W2S main 2000：Direct / B1（校准）/ ProACT / single-combined / adv-only / **skep-only** / DIAL；Macro-F1、FIR、MIR、AUROC、95% CI、成本 | NB03 + Z1 + Z2 + Z6 |
| **Table 2** | 8 骨干跨模型 W2S：Direct vs combined vs skep-only vs DIAL | NB07 + Z1 |
| **Table 3** | Official-8（真实）：Direct / prompt-matched Direct / v1 × {4.1-mini, 4.1, 5.6-terra}，3 次运行均值 ± std，官方双 judge | NB08 + E1 + E2 + E3 + E4 |
| **Table 4** | PM-Hard：同上方法 + A7 / single-combined / skep-only 消融 | NB09 + E1 + E2 + E8 |
| **Table 5** | 难度审计：同一方法在 PM-Ext / PM-Hard / Official-8 上的分数 | NB08/09 |
| **Figure 1** | FIR–MIR 曲线 + SFT/RL 参考点 | Z3 |
| **Figure 2** | 门控收益 vs 骨干强度 | NB07 + E2 |
| **附录** | PM-Ext 全部结果、DB-CSE、Jev 消融、judge 一致性、人类评估、错误分类、案例 | 现有结果 + Z5 + E7 |

---

## 9. 投稿前检查清单

- [ ] 主张从"多智能体对抗"改成"沉默框架门控 + 技能化执行"
- [ ] Official-8 主结果只用 v1；v2 删除或标为事后分析
- [ ] PM-Ext 降到附录，并说明模板化生成、陷阱类型与 prompt 重叠、ideal_tier 由 category 决定
- [ ] 完成 Z1–Z6（\$0）
- [ ] 完成 E1、E2、E8、E7（P0）
- [ ] 所有表格都有 CI 和配对检验；用 bootstrap 替换 McNemar
- [ ] 删除 "calibrated"、"zero hallucination"、"proving O(1)" 等措辞
- [ ] 使用真实模型 ID；不和官方排行榜数字放在同一张表里比较
- [ ] 换成匿名仓库链接
- [ ] Related Work 补上 Inner Thoughts、ProAgent、多智能体辩论、ExpeL/ACE/Dynamic Cheatsheet/GEPA
- [ ] Limitations：Jev 闭源、n 较小、PM-Hard 由作者构建、强骨干上收益减小
