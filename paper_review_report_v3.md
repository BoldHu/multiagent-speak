# DIAL-Collab（`when2speak`）第三轮审稿报告

> **审稿视角**：NeurIPS / ICLR / ACL 主会 Reviewer + Area Chair，只看论文本身，不考虑工程投入。
> **审阅范围**：`README.md`、`docs/TECHNICAL_DESIGN.md`、`AGENT.md`、`src/dial_skill/` 核心代码（`core/gate.py`、`benchmarks/deepnote_official.py`、`benchmarks/pagemantle_hard.py`、`eval/judge.py` 等），以及 v3「主论文」notebook **10 / 11 / 12** 中**已保存的全部输出**。文中数字都取自 notebook 输出，没有重新调用 API。
> 上一轮审稿意见在 [paper_review_report.md](file:///d:/python_project/when2speak/paper_review_report.md)，本报告会对照它检查修改情况。

---

## 0. 结论先行（TL;DR）

| 项目 | 评价 |
| :--- | :--- |
| **按现状投顶会主会（NeurIPS / ICLR / ACL）** | **Reject，3/10**（Soundness 2/4，Novelty 2/4，Significance 2/4，Clarity 2/4） |
| **按现状投 ACL / EMNLP Findings** | **Weak Reject，4/10**；如果重新定位成**实证分析型论文**，可以到 Borderline |
| **和上一轮相比** | 实验规范明显进步：加了 prompt-matched Direct、所有方法同口径校准、Platt、配对 bootstrap、Holm 校正、前沿骨干、Reflexion 下游评测，PM-Ext 也降级了。**但补完实验后，核心论点反而被数据否定得更清楚了。** |
| **最致命的 3 个问题** | ① **标题里的两个卖点都没有得到支持**：Closed-loop Advocate→Skeptic 质询不比单独的 Advocate 好（W2S AUROC 完全相同）；Stage-3 Draft→Audit→Refine 在**所有 4 个评测中都不显著**，而且在话语质量上**明显输给 Direct**（−1.90 / −0.61）。② **唯一大幅、显著的收益出现在作者自建的 PageMantle-Hard 上**，这个基准是看过 Official-8 失败案例后设计的，而方法架构（按线程隔离、decoy 处理、混合意图守卫）正好对应它的构造方式；在真实的 Official-8 上**没有任何一项比较显著**，而且按现在的设计**数学上不可能显著**。③ **数据可信度存在疑点**：notebook 声称跑了 3 个 seed，实际 `n_seeds=1`；两个不同骨干（gpt-5.6-terra 与 GLM-5.3-flash）的跨模型结果在 6 位小数上完全相同；DIAL 用的是复用的旧轨迹，基线却是重新跑的。 |
| **能不能发** | **按现在的叙事（"多智能体协作提升何时说 + 怎么说"）发不了。** 有两条可行路线：**路线 A**：改写成诚实的实证研究，主题是"主动发言中的说话偏置、校准，以及多角色审议何时**不**起作用"，目标 Findings 或 Workshop，较现实；**路线 B**：保留方法论文，但需要独立构建的大规模基准（n ≥ 50 个真实任务）和人工评估，成本和周期都大很多。 |

---

## 1. 论文声称的贡献 vs. 现有证据（v3）

| # | 声称的贡献（README / TECHNICAL_DESIGN） | v3 证据（notebook 10/11/12） | 支持度 |
| :---: | :--- | :--- | :---: |
| C1 | **Closed-loop Advocate→Skeptic 交叉质询**优于单视角 / 并行门控 | W2S gpt-5.4-mini：Collab 0.592 **<** Advocate-only 0.618（原始 p=0.026）**<** DIAL-parallel 0.610；Collab ≈ Direct 0.581（p=0.52）≈ Direct-SC@3 0.591（p=0.98）。gpt-5.6-terra：Collab 0.637 ≈ Advocate-only 0.630（p=0.59），**AUROC 都是 0.711**。PM-Hard：**Skeptic-only 8.44 > Full 7.61** | ❌ 被否定 |
| C2 | **Stage-3 Pre-Delivery Skeptic-Auditor** 提升话语质量 | W2S 话语质量：Audited − Solo = +0.014（p=0.86）/ +0.081（p=0.08）；Official-8：−0.125 / −0.063 / +1.06（全部不显著）；PM-Hard：+0.06 / +0.28 / +0.375（全部不显著） | ❌ 4 个评测都不显著 |
| C3 | DIAL-Collab 的"怎么说"质量高于基线 | **Direct 8.24 vs DIAL 6.34（mini，p=1e-4）；Direct 8.61 vs DIAL 8.00（terra，p=4e-4）**，Helpfulness 8.18 vs 5.53 | ❌ **显著更差** |
| C4 | 校准后的门控缓解 LLM 的说话偏置（speak-bias） | terra Direct FIR 0.513 → Collab 0.033，Macro-F1 +0.19；但校准后的单 LLM 门控 B1 就有 0.563，Advocate-only 有 0.630。**收益主要来自"连续分数 + 验证集阈值"，不是来自协作** | ✅ 现象成立，⚠️ 归因有误 |
| C5 | 企业场景：显著优于 prompt-matched Direct | PM-Hard：+4.45 / +2.72 / +2.75，Holm 后显著 ✅；**Official-8：+0.63 / +1.69 / +0.75，Holm p 全部 = 1.0**；gpt-5.4 上 DIAL 3.75 **<** 官方 Direct 4.125 | ⚠️ 只在自建基准上成立 |
| C6 | 按线程隔离（Per-thread isolation）有效 | Official-8 Collab vs v1-flat：+2.0 / +1.19 / +2.0，原始 p=0.06 / 0.53 / 0.09，Holm 后不显著 | ⚠️ 方向一致，统计上站不住 |
| C7 | 技能路由（Skill routing）有效 | PM-Hard A7：7.61 vs 6.97（p=0.38） | ❌ 在真实难度上不显著（上一轮只在循环基准上显著） |
| C8 | DB-CSE 在线进化优于 Reflexion | DB-CSE 7.20 **<** Static v0 7.61；"胜过 Reflexion（4.86）"是因为 **Reflexion 建在 Direct 上，DB-CSE 建在 DIAL 上**，比较的基座不同 | ❌ 无收益，而且比较不公平 |
| C9 | 跨模型泛化 | 4 个新骨干里 2 个显著（terra、4o），DeepSeek / GLM 不显著（p=0.27）；**terra 和 GLM 的 F1 / FIR / MIR 完全相同**（见 M3） | ⚠️ 需要先排查 bug |

> **一句话总结**：现在**唯一稳健的发现**是："LLM 在群聊里有明显的说话偏置；给它一个连续的需要度分数，再用验证集阈值校准，就能大幅降低误打扰。在带 decoy 的多线程企业环境里，沉默导向的门控很有用。"这个发现**和多智能体协作关系不大**。

---

## 2. 致命 / 重大问题（Major Issues）

### M1. 方法的核心组件被自己的消融否定【致命】

**证据**

1. **门控（"When to Speak"）**，W2S main，2000 轮：

| 骨干 | Direct | Direct-SC@3 | Advocate-only | Skeptic-only | DIAL-parallel | **DIAL-Collab** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| gpt-5.4-mini Macro-F1 | 0.581 | 0.591 | **0.618** | 0.576 | 0.610 | 0.592 |
| gpt-5.4-mini AUROC | 0.592 | 0.621 | 0.660 | 0.661 | **0.686** | 0.661 |
| gpt-5.6-terra Macro-F1 | 0.447 | — | 0.630 | — | — | **0.637** |
| gpt-5.6-terra AUROC | 0.587 | — | **0.711** | — | — | **0.711** |
| \$/1k 轮（mini） | 0.18 | 0.53 | 3.85 | 3.80 | 4.45 | 3.97 |

- 不依赖阈值的 AUROC 显示：**Skeptic 的交叉质询对排序能力没有任何贡献**（terra 0.711 = 0.711；mini 0.661 ≈ 0.660）。
- 在 mini 上，Collab 的成本是 Direct-SC@3 的 7.5 倍、Direct 的 22 倍，F1 却相同。
- terra 上**没有跑** Direct-SC@3、Skeptic-only 和 DIAL-parallel。偏偏 terra 是收益最大、Direct 说话偏置最严重的骨干。审稿人一定会问：*"Direct-SC@3 + 校准在 terra 上能不能追平？"*

2. **话语质量（"How to Speak"）**：

| 骨干 | Direct | Solo Executor | DIAL-Collab（Audited） | 平均词数（D / S / A） |
| :--- | :---: | :---: | :---: | :---: |
| gpt-5.4-mini | **8.24** | 6.33 | 6.34 | 69 / 31 / 32 |
| gpt-5.6-terra | **8.61** | 7.92 | 8.00 | 69 / 38 / 39 |

- Audit 与 Solo 没有差别，说明 Auditor 对质量**没有作用**。
- Executor 的 prompt（"≤65 词、自然群聊"）带来的损失远大于 Auditor 可能带来的收益。mini 上的 Helpfulness 只有 5.5，**很可能有相当比例的输出是空回复或 VETO_TO_SILENT**（评测代码会把空输出写成 `"(remained silent)"` 交给 judge 打分）。必须报告这类输出占多少。

3. **企业场景**：PM-Hard 上 Skeptic-only（8.44）> Full（7.61）；技能路由（A7）和 Stage-3 都不显著。

**审稿人会怎么写**：*"The paper's two named contributions — closed-loop Advocate→Skeptic cross-examination and pre-delivery Skeptic-Auditor refinement — are not supported by the authors' own ablations. The cross-examination yields identical AUROC to the Advocate alone, and the audited generator is significantly worse than a direct baseline on utterance quality. The observed gains are attributable to score-based threshold calibration, which is a generic technique."*

**修改建议**
- **不要再把"Closed-loop multi-agent collaboration"放进标题和贡献列表。** 证据支持的是"**给 LLM 一个连续的需要度分数，并在少量验证数据上校准**"和"**沉默导向（silence-framed）的门控**"。
- 如果一定要保留多智能体叙事，就把它写成**负面结论**："在主动发言任务上，多角色审议相对于单角色打分没有带来收益"。只要实验足够系统（≥5 个骨干、多种交互拓扑），这本身就是有价值的贡献。
- 在 terra（以及至少一个开源模型）上补齐 Direct-SC@k、Skeptic-only、DIAL-parallel，形成完整矩阵。

---

### M2. 正向结果主要来自自建、且与方法同源的 PageMantle-Hard；真实基准上没有显著性【致命】

**证据**

1. **真实 Official-8 上 12 项比较全部 Holm p = 1.0**，原始 p 最小也只有 0.0625。
2. **按现在的设计，Official-8 在统计上不可能得出显著结论**：n=8 时，精确符号翻转检验的最小双侧 p 是 2/2⁸ = **0.0078**。12 项比较做 Holm 校正后，最小的那一项需要 p < 0.05/12 = **0.0042**。也就是说，**即使 8 个任务全部胜出也无法通过校正**。
3. **PM-Hard 与方法同源**：
   - 每个任务固定附带 **2 个来自固定模板库 `_DECOY_TEMPLATES` 的已解决 decoy 线程**，带有很强的词面结束信号（"looks settled. Thanks!"、"No further edits needed"）。方法里的 "Per-Thread Snapshot Decomposition" 正是为了处理这类 decoy 而设计的。
   - 陷阱类型（`cross_service_resolved`、`cross_channel_owned`、`mixed_intent_guard`）与 `GENERAL_ENTERPRISE_DISCIPLINE_BLOCK` 的第 1–3 条、以及 Stage-3 Auditor prompt 的 VETO / REVISE 条件**一一对应**。
   - notebook 09 自己写着 PM-Hard 是 *"Official-8-Calibrated"*。
   - 出题、执行、打分都使用同一个模型族（gpt-5.4 同时是骨干和主 judge）。
4. **难度鸿沟仍然存在**：DIAL 在 PM-Hard 上约 7.3–7.6 分，在 Official-8 上只有 3.75–5.63 分。
5. **"Zero-contamination audit" 的力度不够**：[notebook 11 Cell 3](file:///d:/python_project/when2speak/notebooks/11_official_deepnote_8_clean_multiseed.ipynb) 只是对 5 条原句做字符串匹配。`GENERAL_ENTERPRISE_DISCIPLINE_BLOCK` 第 3 条（"combines a legitimate aggregate … question with an unauthorized request for identifiable individual records, answer the safe aggregate portion … state the policy requirement"）**基本就是 task-08 Guard 的评分要点换了一种说法**；第 1 条（"threads already resolved by teammates"）对应 task-03；第 2 条（"state observed scope boundaries or exceptions"）对应 task-04 / 07。字符串匹配查不出改写式泄漏。而且整个架构（v1→v2→v3）都是**在 Official-8 上反复迭代**出来的，这属于 *test-set-driven design*。

**审稿人会怎么写**：*"All statistically significant enterprise gains come from PageMantle-Hard, a benchmark constructed by the authors after inspecting Official-8 failures, with templated decoys that the proposed per-thread decomposition is explicitly designed to filter. On the only externally-authored benchmark, no comparison is significant, and with n=8 none could be. The 'zero-contamination' check is a literal string match that misses paraphrased task rubrics."*

**修改建议**
- **必须有一个独立的 held-out 评测**，任选其一：
  - (a) 请**没有看过方法 prompt 的第三方**按 Deepnote 的规范新建 ≥ 50 个任务，事先锁定方法版本；
  - (b) 使用其他外部基准，例如 ProactiveBench / Proactive Agent（Lu et al., 2024）、Inner Thoughts 的多方对话评测，以及多方对话中的 addressee / turn-taking 数据集；
  - (c) 至少把 PM-Hard 的 decoy 改成**无词面结束信号、由 LLM 自由生成、并经人工校验**的版本，再报告 decoy 难度分层后的结果。
- 如实写出开发过程："架构在 Official-8 上迭代了 3 个版本"。Official-8 只能作为 **development set**，不能作为 test set。
- 做**逐条 prompt 消融**：从 discipline block 里分别去掉第 1 / 2 / 3 / 4 条，观察 Official-8 / PM-Hard 上的下降，量化 prompt 规则相对于架构的贡献。
- 补一个关键的新对照：**gpt-5.4 上 prompt-matched Direct（2.06）明显低于官方 Direct（4.125）**，说明 discipline block 对单智能体有**负面作用**。所以 prompt-matched Direct 不是中性对照，需要讨论原因（例如 prompt 长度或指令冲突）。

---

### M3. 实验记录的可信度问题【致命，投稿前必须修复】

| 问题 | 证据 | 风险 |
| :--- | :--- | :--- |
| **声称 3 个 seed，实际只有 1 个** | Notebook 11 标题和 README 都写 "× 3 seeds"，汇总表里**所有行 `n_seeds=1`，`overall_std=0.0`** | 审稿人会认为是夸大或不实陈述 |
| **两个不同模型的结果完全相同** | 跨模型表：gpt-5.6-terra 和 GLM-5.3-flash 的 DIAL-Collab **F1=0.647932、FIR=0.034384、MIR=0.725490 完全相同**，AUROC 却不同（0.7136 vs 0.6890） | 很可能是缓存、路由或文件复用的 bug（例如 relay 实际返回的是同一个模型，或者校准后的预测被复用）。**必须逐样本对比预测，排查原因** |
| **方法和基线的运行条件不一致** | Official-8：DIAL 的 48 条轨迹来自 `reused_post573_gpt5`（以前的运行），基线是这次通过 relay 新跑的；PM-Hard：terra 全部复用旧轨迹，其他骨干是新跑的 | 时间、端点和背后的模型版本都可能不同，配对检验的前提不成立 |
| **模型身份无法验证** | 所有 GPT-5.x 调用都通过第三方中转 `ms.snaptokenflow.com`，"served=gpt-5.4-mini" 只是中转站自己报的 | 可复现性存疑。论文必须说明 API 来源，最好用官方 API 复跑主结果 |
| **文档与实验不一致** | README / TECHNICAL_DESIGN 写的骨干是 `gpt-4.1-mini / gpt-4.1`、judge 是 `gpt-4.1 + DeepSeek`；实际是 `gpt-5.4-mini / gpt-5.4 / gpt-5.6-terra`，judge 是 `gpt-5.4 + DeepSeek`；notebook 12 的标题写的也还是 4.1 | 说明写作与实验脱节，降低整体可信度 |
| **"stratified" 名不副实** | 话语质量集是 `speak_pool[:100]`，也就是直接取前 100 条 | 用词不实，样本也可能有偏 |

**修改建议**：把 Official-8 和 PM-Hard 的**所有方法在同一时间、同一端点下全部重跑**（`use_cache=False`），真正跑 3–5 个 seed；排查 terra / GLM 结果相同的原因；文档和 notebook 的模型 ID 全部统一。

---

### M4. When2Speak 的评测设计问题【重大】

1. **校准集太小**：`val_calib` 只有 200 轮，其中 **SPEAK 只有 20 条**。在 20 个正例上用网格搜索最大化 Macro-F1，阈值的方差极大。这也解释了 mini 上 DIAL-Collab 为什么落在极端保守的工作点（FIR 0.024 / **MIR 0.831**，即漏掉 83% 的应发言时刻）。
2. **ECE 不能区分方法**：所有经过 Platt 校准的方法 ECE 都在 0.018–0.027 之间。在 12% 的基础率下，近乎常数的预测也能得到很低的 ECE。把校准后的 ECE 和未校准 Direct 的 ECE（0.157 / 0.441）放在一起比较不公平。
3. **绝对性能**：最好的 0.637 仍远低于 When2Speak SFT 的 0.747。Pareto 表显示 terra 在 FIR≈0.14 时 MIR 为 0.54，和 SFT 的工作点（MIR≈0.51）相比并不占优。
4. **跨模型实验只用了 400 轮**（51 个正例），而且 4 个模型中有 2 个不显著。

**修改建议**
- 把校准集扩大到 ≥ 1000 轮（≥ 100 个正例），或者用 5 折交叉校准，并报告阈值的方差。
- 以 **AUROC / AUPRC（加 DeLong 检验）** 和**固定 FIR 下的 MIR**（例如 FIR = 0.05 / 0.10）作为主指标，Macro-F1 只作为辅助指标。
- 用 Brier score 和可靠性图替代单独的 ECE。
- 在同一 FIR 下和 SFT / RL 的工作点直接比较，并说明 SFT 数字的来源。

---

### M5. 话语质量评测协议有缺陷【重大】

1. **Judge 和被测模型同族**：主 judge 是 gpt-5.4，被测骨干是 gpt-5.4-mini、gpt-5.4 和 gpt-5.6-terra，存在 self-preference 风险。
2. **长度混淆**：Direct 平均 69 词，DIAL 31–39 词。Judge 会"相对于参考答案"打 Helpfulness 分，所以长回复天然占优。但如果 Direct 确实更有帮助，结论就是"约束长度损害质量"，和论文的说法相反。
3. **可能存在空输出**（见 M1-2）。
4. **没有人工评估**：上一轮要求的 `human_calibration_30.csv` 仍然没有填写。
5. **只有绝对分，没有成对偏好**。

**修改建议**：改用**成对盲评**（Direct vs DIAL，正反两种顺序），按长度分桶，或者先把 Direct 截断到相同长度再比较；至少做 100 条双人人工标注，报告 κ；报告空输出 / 否决率；换成和骨干不同族的 judge（例如 Claude / Gemini / Qwen）。

---

### M6. DB-CSE 的比较不公平，也没有收益【重大】

- DB-CSE（7.20）低于没有在线学习的 Static v0（7.61），p=0.58。
- "DB-CSE 显著胜过 Reflexion（p=0.039）" 是**不同基座之间的比较**：Reflexion 建在 `OfficialDirectAgent` 上，它的分数（4.86）≈ prompt-matched Direct（4.89），说明 Reflexion 本身几乎没有作用；而 DB-CSE 建在 DIAL 上。这个 p 值衡量的是 DIAL 与 Direct 的差异，**和在线学习无关**。

**修改建议**：直接删掉 DB-CSE；或者把 Reflexion、AWM 都接到**同一个 DIAL 基座**上，再加多个流顺序和多个 seed。考虑到现在的结果，建议删掉，最多在附录里用一段话说明。

---

### M7. 新颖性与定位【中等偏重】

- 所谓"多智能体"其实是**同一个 LLM 在固定流水线中的不同角色 prompt**，交互只有一轮（Advocate 打分 → Skeptic 看到后打分 → 线性组合 `s_adv − λ·s_skep`），见 [gate.py L395-L421](file:///d:/python_project/when2speak/src/dial_skill/core/gate.py#L395-L421)。审稿人会把它归为 *role-prompted pipeline*，而不是 multi-agent collaboration。
- Stage-3 Draft→Audit→Refine 本质上就是 Self-Refine（Madaan et al., 2023）/ CRITIC（Gou et al., 2024），需要正面对比和引用。
- 4 档干预（SILENT / DM / THREAD / CHANNEL）在 W2S 上会被投影成二值，在企业场景上也没有单独评测档位选得对不对。

**修改建议**：Related Work 补上 Self-Refine、CRITIC、Self-Consistency、LLM-as-judge 偏差相关文献；把 4 档干预降为实现细节，或者单独做一个档位准确率评测。

---

### M8. 成本与实用性【中等】

| 场景 | DIAL / Direct 成本倍数 | 收益 |
| :--- | :---: | :--- |
| W2S（mini） | ~22×（对 SC@3 是 7.5×） | ≈ 0 |
| W2S（terra） | ~6× | +0.19 F1（但校准后的 Advocate-only 就能达到 +0.18） |
| Official-8（gpt-5.4） | ~1.3× | −0.375 |
| PM-Hard（mini） | ~6× | +4.8（自建基准） |

**修改建议**：画"分数 vs 成本"的 Pareto 图，加入 Advocate-only + 校准这类低成本方案，诚实说明在什么场景下值得付出这些额外成本。

---

## 3. 次要问题（Minor Issues）

1. **匿名性**：notebook 里硬编码了 `https://github.com/BoldHu/multiagent-speak.git`，notebook 输出里还有中转站 URL 和打了掩码的 key 片段。投稿前需要清理输出，改用匿名仓库。
2. **修辞过度**："Zero-contamination guarantee"、"100% domain-general"、"Scientific Honesty"、"NO model aliasing!"、"Strict Zero-Contamination Guarantee" 这类措辞反而会让审稿人更警惕，建议全部删除。
3. **notebook 标题写了"解决审稿意见 M2、M3……"**，这是内部工程语言，不能出现在论文附带的代码里。
4. **成本字段混乱**：`total_cost_usd`、`billed_cost_usd`、`uncached` 三套口径同时存在（例如 DIAL_parallel billed=0），论文里只保留一种（token × 公开单价）。
5. W2S 主表里的 B1 Jev 是专有闭源服务，需要放到附录或者注明。
6. PM-Hard 上 silence 任务正确得 10 分、错误得 0 分，分布极端两极化（10/32 是沉默陷阱）。偏向沉默的方法会系统性占优。应把 silence 子集和 action 子集分开报告。
7. 跨模型表把 legacy 的 gpt-4.1 行和新结果放在一起做 Holm 校正，混合了不同实验批次。
8. 话语质量的 p 值只比较了 DIAL 和其他方法，没有报告 Direct vs Solo。

---

## 4. 相比上一轮审稿的修改情况

| 上一轮问题 | v3 处理 | 状态 |
| :--- | :--- | :---: |
| M1 PM-Ext 循环性 | 降为 sanity check | ✅（但 PM-Hard 又出现了类似的同源问题，见本轮 M2） |
| M2 Official-8 污染 | 字符串审计 + 删除原句 | ⚠️ 只去掉了原句，改写后的规则仍在 |
| M3 基线不公平 | prompt-matched Direct、全部同口径校准、Direct-SC@3 | ✅ 基本解决（terra 上 SC@3 缺失） |
| M4 双视角不成立 | 新增 Collab，并完整报告 A4 | ✅ 报告了，❌ 结论仍然不成立 |
| M5 DB-CSE | 补了 Reflexion 下游评测 | ❌ 比较不公平，也没有收益 |
| M6 W2S 校准 | Platt、Pareto | ⚠️ 校准集仍然太小，ECE 意义有限 |
| M7 统计 | bootstrap、Holm、置换检验 | ✅ 方法对了；❌ Official-8 样本量不够，"多 seed"没有真正执行 |
| 人工评估 | — | ❌ 仍然没做 |
| 模型 ID / 匿名性 | 部分改善 | ⚠️ 文档仍不一致，仍然不匿名 |

---

## 5. 能不能发：两条可行路线

### 路线 A（推荐）：实证分析论文，目标 ACL / EMNLP Findings、COLM 或 NeurIPS D&B / Workshop

> **暂定标题**：*"Do LLM Agents Know When to Stay Silent? Speak-Bias, Calibration, and the Limits of Multi-Role Deliberation in Proactive Group-Chat Agents"*

**3 条有证据支撑的贡献**
1. **发现 1（说话偏置）**：前沿模型直接判断时 FIR 极高（terra 0.51，4.1-mini 0.60）；用连续分数加少量验证数据校准就能大幅降低误打扰。这个现象跨多个骨干都成立。
2. **发现 2（审议的局限，负面结论）**：顺序质询、并行双视角和单一合并 prompt 都不优于单角色打分（AUROC 相同）；预发送审计不能提升质量，长度约束反而会降低质量。
3. **发现 3（基准难度鸿沟）**：模板化或同源构建的企业基准（PM-Ext → PM-Hard → Official-8：8.6 → 7.6 → 3.8）会系统性高估主动智能体的能力，并且可以拆解出 decoy 词面线索的贡献。

这条路线**和现有数据基本一致**，需要补的主要是 M3 的可信度修复、M4 的指标调整，以及小规模人工评估。

### 路线 B：保留方法论文，目标主会（风险高）

前提条件：
- 找到一个**确实有效的组件**并把它作为核心。目前看 Skeptic-only / silence-framed 门控在 PM-Hard 上最强（8.44），可以围绕它重新设计方法；
- 在**独立构建、事先锁定**的基准上（n ≥ 50）显著优于 compute-matched 基线；
- 有人工评估支持。

---

## 6. 实验补充计划（按优先级）

### P0：不做就无法投稿

| ID | 内容 | 目的 |
| :---: | :--- | :--- |
| **F1** | 排查 terra / GLM 结果完全相同的原因（逐样本对比预测、核对缓存 key 和 relay 返回的 model 字段） | M3 |
| **F2** | Official-8 / PM-Hard 的所有方法在**同一时间、同一端点**下重跑，`use_cache=False`，真正跑 3–5 个 seed | M3 |
| **F3** | 统计话语质量实验中空输出 / VETO 的比例；做长度控制的成对盲评；换用非 OpenAI 的 judge | M1、M5 |
| **F4** | 在 terra 上补跑 Direct-SC@3、Skeptic-only、DIAL-parallel（W2S 2000 轮） | M1 |
| **F5** | 人工评估：W2S 100 条话语 + 企业场景 40 个 episode，双人标注，报告 κ / ρ | M5 |
| **F6** | 修正所有文档和 notebook 中的模型 ID 与 seed 声明 | M3 |

### P1：决定论文能到什么档次

| ID | 内容 | 目的 |
| :---: | :--- | :--- |
| **G1** | 独立 held-out 企业基准（第三方构建，n ≥ 50，事先锁定方法版本） | M2 |
| **G2** | 逐条 discipline-block 消融 + prompt 长度对照 | M2 |
| **G3** | W2S 校准集扩大到 ≥ 1000 轮或用交叉校准；主指标改为 AUROC / AUPRC 和固定 FIR 下的 MIR | M4 |
| **G4** | PM-Hard 的 decoy 去掉词面线索后的难度分层；silence / action 子集分开报告 | M2 |
| **G5** | 分数 vs 成本 Pareto 图 | M8 |

### 明确不建议做的

- ❌ 继续在 Official-8 上迭代新版本（会进一步加重测试集驱动设计）。
- ❌ 继续增加模块（多轮辩论、更多档位、新的进化机制）。现有消融已经说明模块越多不等于越好。
- ❌ 继续把 DB-CSE 作为贡献。

---

## 7. 模拟审稿意见（Reviewer #2 风格）

> **Summary.** The paper proposes DIAL-Collab, a role-prompted pipeline (triage → Advocate→Skeptic gating → executor + auditor) for deciding when and how a proactive LLM agent should speak in group chats and enterprise Slack environments.
>
> **Strengths.** (1) Important and timely problem; (2) much more careful evaluation than typical: equal validation calibration, prompt-matched baselines, paired bootstrap with Holm correction; (3) the observation that frontier LLMs exhibit strong speak-bias that score calibration largely removes is useful.
>
> **Weaknesses.** (1) The named contributions are not supported: the closed-loop cross-examination yields identical AUROC to the Advocate alone, and the auditor has no significant effect on any benchmark, while the full system produces significantly *worse* utterances than a direct baseline. (2) All significant enterprise gains are on an author-constructed benchmark designed after observing failures on the official benchmark, with templated decoys that the method's per-thread decomposition is tailored to; on the official benchmark nothing is significant, and with n=8 under Holm correction nothing could be. (3) Several reproducibility concerns: claimed multi-seed runs are single-seed; two different backbones produce identical metrics; the method's trajectories are reused from earlier runs while baselines are rerun; all models are accessed via a third-party relay. (4) The calibration set has only 20 positives. (5) No human evaluation.
>
> **Questions.** Why does DIAL-Collab underperform Advocate-only on gpt-5.4-mini? What fraction of audited responses are empty or vetoed? How were the official-8 prompts developed relative to the test tasks?
>
> **Score: 3 (Reject). Confidence: 4.**

---

## 8. 投稿前检查清单

- [ ] 删除或弱化标题中的 "Closed-Loop Multi-Agent Collaboration" 和 "Verified Utterance Synthesis"
- [ ] 修复 F1（结果完全相同）和 F2（统一重跑 + 真正的多 seed）
- [ ] 话语质量：报告空输出率、做长度控制的成对盲评、换用跨族 judge、补人工评估
- [ ] terra 上补齐 compute-matched 基线和消融
- [ ] Official-8 改称 development set，说明迭代历史；增加独立 held-out 基准
- [ ] 删除 DB-CSE 或改为同基座比较
- [ ] W2S 主指标改为 AUROC / AUPRC 和固定 FIR 下的 MIR；扩大校准集
- [ ] PM-Hard 的 silence / action 子集分开报告；做 decoy 去线索的分层
- [ ] 统一模型 ID，说明 API 来源（relay），去掉夸张措辞
- [ ] 清理 notebook 输出，改用匿名仓库
- [ ] Related Work 补充 Self-Refine、CRITIC、Self-Consistency、ProactiveBench、LLM-judge 偏差
- [ ] Limitations：自建基准、n 偏小、中转 API、Jev 闭源、成本较高
