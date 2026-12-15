# 论文核心章节中文初稿（Method + Experiments）

> **对应英文 ACL 投稿手稿**：[`paper/main.tex`](main.tex) / [`paper/main.pdf`](main.pdf)  
> **参考标题（英文）**：*When Should Proactive LLM Agents Stay Silent? Speak-Bias, Score Calibration, and the Limits of Multi-Role Deliberation*  
> **参考标题（中文）**：*主动式大语言模型智能体何时应当保持沉默？发言偏差、分数校准与多角色审议的边界*  
> **数据口径说明**：本文全部实验数据严格汇总自已执行的 NB10（`When2Speak`）、NB11（`Deepnote Official-8`）与 NB12（`PageMantle-Hard`）最终输出，未修改原始代码与实验记录；所有主要结论均给出配对显著性检验与 Holm–Bonferroni 多重校正结果，对正向提升与负向/无显著增益消融均作客观呈现。

---

## 3 方法：DIAL-Collab 主动参与框架（Method）

我们将多人对话与共享企业工作区中的主动参与建模为序列化决策问题。在时刻 $t$，智能体观测对话历史 $\mathcal{H}_t = \{m_1, \dots, m_t\}$（在企业环境中同时包含多频道工作区上下文与只读/写入工具集 $\mathcal{T}$），需要输出干预层级 $a_t \in \{\texttt{SILENT}, \texttt{DM}, \texttt{THREAD}, \texttt{CHANNEL}\}$，并在 $a_t \neq \texttt{SILENT}$ 时生成对应回复 $r_t$。

为系统解耦“信息筛选—阈值校准—多角色审议—草稿审计—在线演化”各环节的真实贡献，我们设计了模块化三阶段架构 **DIAL-Collab**（见 [`fig1_framework.pdf`](figures/fig1_framework.pdf)），其每一组件均可被严格、独立地消融。

### 3.1 第一阶段：决策变更分流与对称共享证据板（Stage 1: Triage & SSES）

未过滤的多人群聊和企业 Slack 快照中包含大量寒暄噪音与已解决讨论串。第一阶段首先利用轻量级消息分流器对活跃窗口内的每条消息 $m_i$ 进行打分，估计三类信号：（1）该消息改变参与决策的概率 $p_{\mathrm{dc}}(m_i) \in [0, 1]$；（2）是否包含显式的接管/已解决信号（例如团队成员已认领任务或确认结束）；（3）覆盖 8 类企业技能（*find, explain, analyze, check, diagnose, decide, coordinate, guard*）及 *none* 的概率分布。

**快速沉默短路与平衡剪枝。** 若窗口内最大决策变更概率低于保守跳过下限（$\theta_{\mathrm{skip}} = 0.15$）且不存在超过需求下限（$\theta_{\mathrm{need}} = 0.25$）的消息，系统直接短路输出 $\texttt{SILENT}$。否则，系统在长度预算 $K_{\mathrm{slate}}$ 内（`When2Speak` 短群聊为 $3$--$4$ 轮；企业多频道场景为 $6$ 轮）构建紧凑的**对称共享证据板（Symmetric Shared Evidence Slate, SSES）** $\mathcal{S}_t$：固定保留最近 $2$ 轮上下文，并在较早消息中平衡保留高 $p_{\mathrm{dc}}$ 的**干预需求线索**与**推迟/沉默线索**，避免单向过滤偏差。基于选中索引集合 $\mathcal{I}_t$，按时间衰减系数 $\beta = 0.85$ 计算技能先验：

$$\pi_t(k) = \frac{\sum_{i \in \mathcal{I}_t} \beta^{\,t - i}\, p_{\mathrm{dc}}(m_i)\, p(k \mid m_i)}{\sum_{i \in \mathcal{I}_t} \beta^{\,t - i}\, p_{\mathrm{dc}}(m_i) + \varepsilon}$$

随后将 $\mathcal{S}_t$ 渲染为规范文本并附带 SHA-256 摘要 $h(\mathcal{S}_t)$，确保下游所有审议角色看到完全一致的证据输入（**证据对称不变量**）。在多频道企业工作区（`Official-8` 与 `PageMantle-Hard`）中，第一阶段还会按频道与讨论串切分 Slack 快照以隔离干扰线程；当分流器检测到跨服务核验需求（$\theta_{\mathrm{recon}} = 0.45$）时，触发有界只读侦察（最多 $3$ 次工具调用，软上限 $30\text{s}$）并将查证摘要写入证据板。

### 3.2 第二阶段：校准对抗边界门控与四级动态降级（Stage 2: Calibrated Margin Gating）

相比直接向 LLM 提问二元“是否发言”，第二阶段在统一证据板 $\mathcal{S}_t$ 上采用连续打分与校准边界门控。在完整的序列化审议模式（`DIAL-Collab`）下，两个角色依次基于同一 $\mathcal{S}_t$ 打分：

1. **支持者（Advocate）**：评估干预收益，输出连续需求分数 $s_{\mathrm{adv}} \in [0, 1]$、结构化证据声明 $c_{\mathrm{adv}}$、推荐技能 $\hat{k}$ 及最小有效广播层级。
2. **质疑者（Skeptic）**：当 $s_{\mathrm{adv}} \ge 0.35$ 时触发，审查 $(\mathcal{S}_t, s_{\mathrm{adv}}, c_{\mathrm{adv}})$ 是否存在人类已接管、证据不足或打扰成本过高等反证，输出打扰/克制分数 $s_{\mathrm{skep}} \in [0, 1]$ 及最大可接受广播层级 $c_{\max}$。

**对抗边界与四级降级梯。** 记路由技能卡 $k$ 的边界偏移与降级偏置分别为 $\delta_k, \gamma_k$（静态评测与对话场景中恒为 $0$）。第二阶段计算标量差分边界 $\Delta_t$ 与认知分歧度 $U_t$：

$$\Delta_t = s_{\mathrm{adv}} - \lambda\, s_{\mathrm{skep}} - \delta_k, \qquad U_t = \min(s_{\mathrm{adv}}, s_{\mathrm{skep}})$$

其中 $\lambda > 0$ 控制对打扰成本的厌恶程度。若 $s_{\mathrm{adv}} < \theta_{\mathrm{floor}}$ 或 $\Delta_t < \tau_{\mathrm{dm}}$，则输出 $\texttt{SILENT}$；否则由有序阈值 $\tau_{\mathrm{dm}} < \tau_{\mathrm{thread}} < \tau_{\mathrm{channel}}$ 将 $\Delta_t$ 依次映射至 $\texttt{DM\_NUDGE}$（1 级）、$\texttt{THREAD\_BRIEF}$（2 级）与 $\texttt{CHANNEL\_INTERVENE}$（3 级）。当满足以下任一条件时，原始层级每次向下退一级（下限为 1 级且受双角色通道共识上限约束）：（1）高认知分歧（$U_t \ge 0.55$ 且原始层级 $\ge 2$）；（2）质疑者通道上限低于当前层级且 $s_{\mathrm{skep}} \ge 0.60$；（3）在线技能降级偏置 $\mathrm{round}(\gamma_k) > 0$。

**诊断性门控消融变体。** 为严格区分“连续打分 + 证据压缩”与“序列化质询”的各自贡献，我们在同一证据板 $\mathcal{S}_t$ 上构造了 4 个核心变体：
- `A4_single_combined`：单次 LLM 调用同时输出 $s_{\mathrm{adv}}$ 与 $s_{\mathrm{skep}}$；
- `A4_advocate_only`：仅运行支持者，令 $s_{\mathrm{skep}} = 0$，$\Delta_t = s_{\mathrm{adv}} - 0.5 - \delta_k$；
- `A4_skeptic_only`：仅运行质疑者，令 $s_{\mathrm{adv}} = 1 - s_{\mathrm{skep}}$，$\Delta_t = (1 - s_{\mathrm{skep}}) - 0.5 - \delta_k$；
- `DIAL_parallel`：支持者与质疑者**独立并行**打分，质疑者不可见支持者的理由与分数，用于分离“并行集成”与“序列化交叉质询”。

**统一验证集校准协议。** 既有主动智能体研究常见的方法论偏差，是将经过调参的多阶段流水线与未校准的二元提示直接对比。本文在 `When2Speak` 上对**所有连续打分基线与消融变体**（含 `B0_direct_sc3`、`B1_single_llm`、`B2_proact` 及全部 Stage-2 变体）均严格在独立验证集（$N_{\mathrm{val}} = 200$，含 $20$ 条 `SPEAK` 样本）上执行相同的 $(\lambda, \tau)$ Macro-F1 网格搜索，并在验证集上拟合一维 Platt 缩放 $P(y=1 \mid \Delta_t) = \sigma(a \Delta_t + b)$ 以评估概率校准误差（ECE），不改变 AUROC/AUPRC 排序。进一步扫描已保存测试边界上的 $(\lambda, \tau)$，可在零额外 API 开销下获得连续的 FIR–MIR 帕累托前沿。

### 3.3 第三阶段：工具执行、发送前审计与在线技能演化（Stage 3: Execution, Audit & DB-CSE）

当第二阶段放行干预时，执行器基于对话上下文（`When2Speak`）或 11 项企业服务工具（`PageMantle`，上限 $7$ 次工具调用 / $180\text{s}$）起草回复。企业场景中，执行器加载对应的**双边界技能卡**（同时规定正向查证步骤与负向克制边界）以及通用企业规范指令（如引用核实记录 ID、区分测试与生产环境、严守隐私边界）。为剥离“提示词内容”与“系统架构”的混淆，我们在企业基线中同步引入**提示词对齐直接基线（`B0_prompt_matched_direct`）**，将完全相同的规范指令注入单智能体基线。

**发送前质疑审计器（Stage-3 Audit）。** 回复发送前，可选的第三阶段审计器核查草稿与已收集证据的一致性，决定直接通过、触发至多 $1$ 次定向修订，或否决并退回 $\texttt{SILENT}$。我们在全部四组实验中均消融该模块（`DIAL_Collab_no_stage3_audit` / `Solo_Executor`）以检验其实际价值。

**双边界上下文技能演化（DB-CSE）。** 在线流式企业评测中，DB-CSE 依据历史回合反馈更新各技能卡的标量偏移 $(\delta_k, \gamma_k)$ 及边界规则文本：

$$\delta_k \leftarrow \mathrm{clip}\!\left(\delta_k + \eta_{\mathrm{fp}}\mathbb{I}_{\mathrm{FP}} - \eta_{\mathrm{fn}}\mathbb{I}_{\mathrm{FN}},\, -0.35,\, 0.35\right), \quad \gamma_k \leftarrow \mathrm{clip}\!\left(\gamma_k + \eta_{\mathrm{sc}}\mathbb{I}_{\mathrm{overscope}},\, 0,\, 2.0\right)$$

其中 $\eta_{\mathrm{fp}} = 0.04$、$\eta_{\mathrm{fn}} = 0.06$、$\eta_{\mathrm{sc}} = 0.25$，真阳性回合施加 $0.98$ 衰减；候选文本规则经历史锚点托管门控检验通过后方予提交。

---

## 4 实验设置（Experimental Setup）

### 4.1 评测基准与数据切分

1. **When2Speak 多人对话轮次预测与话语质量（NB10）**：采用对话级分层抽样以杜绝同一对话跨集泄漏，划分独立验证校准集（$N_{\mathrm{val}} = 200$，$20$ 条 `SPEAK`）、跨模型家族先导测试集（$N = 400$，$51$ 条 `SPEAK`）与主测试集（$N = 2{,}000$，$249$ 条 `SPEAK` / $1{,}751$ 条 `SILENT`，正例占比 $12.45\%$）。话语质量基准从测试集金标 `SPEAK` 轮次中分层抽取 $N = 100$ 条，将“怎么说”与“何时说”解耦评测。
2. **Deepnote Official-8 真实工作区基准（NB11）**：完整包含开源 `agent-initiative-benchmark` 的全部 $8$ 个多服务企业任务（*Find, Explain, Analyze, Verify, Diagnose, Decide, Coordinate, Guard*；含 $7$ 个行动任务与 $1$ 个沉默陷阱 `task-03`），运行于 Deepnote 原生 11 服务仿真环境（Slack、Linear、Notion、Stripe、HubSpot、Analytics、SQL 数据仓库、Calendar 等），固定随机种子 $\text{seed} = 42$。
3. **PageMantle-Hard 多频道压力评测集与在线流（NB12）**：基于相同 11 服务运行时构建的 $56$ 任务控制压力集，实体与记录 ID 严格跨集不重叠：包含 $32$ 个留出评测任务（$22$ 个行动任务 + $10$ 个跨服务隐藏沉默陷阱）及 $24$ 个在线演化流任务（$3$ 波 $\times 8$ 任务）。每项任务均在活跃线程外穿插 $2$ 个跨频道已解决干扰线程，并沿用 Deepnote 严格的零分红线（`important_mistakes`）规则。鉴于 `PageMantle-Hard` 是在诊断 `Official-8` 失败模式后设计的且干扰线程具有较强结构规律，我们将其明确界定为**受控诊断压力基准**，并与无脚本的 `Official-8` 并列对比以衡量真实性落差。

### 4.2 骨干模型、基线与统一评测协议

- **骨干模型**：主评测覆盖三档 GPT-5 模型（`gpt-5.4-mini`、`gpt-5.4`、`gpt-5.6-terra`），并在 `When2Speak` 上纳入轻量级本地分流分类器（`jev-latest`）以及 `gpt-4o`、`DeepSeek-V4.1-Flash`、`GLM-5.3-flash` 开展跨家族泛化检验；同时保留按 `sample_id` 严格对齐的 `gpt-4.1-mini` / `gpt-4.1` 历史只读对照行。所有未缓存推理成本均由实测 token 消耗与标准单价确定性核算。
- **对比基线**：对话时机任务对比未校准直接聊天（`B0_direct`）、校准 3 次自一致性（`B0_direct_sc3`）、校准单次 LLM 门控（`B1_single_llm`）、校准故障感知门控（`B2_proact`）及 4 个 Stage-2 消融变体；企业任务对比官方直接 ReAct 基线（`B0_official_direct` / `B0_direct_hard`）、提示词对齐基线（`B0_prompt_matched_direct`）、无线程隔离扁平版（`DIAL_v1_flat`）、去审计/去技能路由/仅质疑者门控消融，以及在线 `Reflexion` 与 `DB-CSE` 对照。
- **盲审双裁判与统计检验**：全部话语质量与企业任务均采用统一跨家族盲审双裁判（`gpt-5.4` + `DeepSeek-V4.1-Flash`，$T=0.0$，候选哈希匿名化）。`When2Speak` 显著性采用配对 Bootstrap 重采样（$5{,}000$ 次）；话语质量与企业评分采用双侧配对符号翻转置换检验（$10{,}000$ 次；`Official-8` 上穷举全部 $2^8 = 256$ 种符号组合），并在各假设族内统一施行 Holm–Bonferroni 多重比较校正（$\alpha = 0.05$）。

---

## 5 实验结果与深度分析（Experiments & Analysis）

### 5.1 When2Speak 多人对话轮次时机评测（NB10）

#### 表 1：When2Speak 主测试集（$N = 2{,}000$）综合对比与门控消融

| 骨干模型 | 方法 | Macro-F1 [95% CI] $\uparrow$ | SPEAK F1 $\uparrow$ | FIR $\downarrow$ | MIR $\downarrow$ | AUROC $\uparrow$ | AUPRC $\uparrow$ | ECE $\downarrow$ | 成本 (\$/1k) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `jev-latest` | B1 Single-Gate (Cal.) | 0.580 [0.553, 0.607] | 0.287 | 0.154 | 0.651 | 0.649 | 0.243 | 0.024 | 0.50 |
| `gpt-5.4-mini` | B0 Direct (Uncal.) | 0.581 [0.555, 0.609] | 0.282 | 0.136 | 0.679 | 0.592 | 0.165 | 0.157 | **0.18** |
| `gpt-5.4-mini` | B0 Direct SC@3 (Cal.) | 0.591 [0.566, 0.620] | 0.295 | 0.125 | 0.675 | 0.621 | 0.200 | 0.021 | 0.53 |
| `gpt-5.4-mini` | B1 Single-LLM (Cal.) | 0.538 [0.513, 0.567] | 0.158 | 0.044 | 0.888 | 0.614 | 0.193 | 0.025 | 0.23 |
| `gpt-5.4-mini` | B2 ProACT (Cal.) | 0.536 [0.513, 0.561] | 0.225 | 0.192 | 0.703 | 0.583 | 0.164 | 0.025 | 0.36 |
| `gpt-5.4-mini` | A4 Single-Combined | 0.555 [0.527, 0.583] | 0.219 | 0.109 | 0.783 | 0.599 | 0.170 | 0.025 | 3.67 |
| `gpt-5.4-mini` | A4 Advocate-Only | **0.618** [0.587, 0.652] | 0.312 | 0.049 | 0.751 | 0.660 | 0.287 | 0.022 | 3.85 |
| `gpt-5.4-mini` | A4 Skeptic-Only | 0.576 [0.552, 0.603] | 0.296 | 0.187 | **0.598** | 0.661 | 0.208 | 0.020 | 3.80 |
| `gpt-5.4-mini` | DIAL-Parallel | 0.610 [0.582, 0.640] | **0.316** | 0.095 | 0.687 | **0.686** | **0.309** | **0.018** | 4.45 |
| `gpt-5.4-mini` | **DIAL-Collab (Seq.)** | 0.592$^{\dagger}$ [0.561, 0.627] | 0.252 | **0.024** | 0.831 | 0.661 | 0.298 | 0.023 | 3.97 |
| `gpt-5.6-terra` | B0 Direct (Uncal.) | 0.447 [0.426, 0.467] | 0.259 | 0.513 | **0.313** | 0.587 | 0.149 | 0.441 | 1.40 |
| `gpt-5.6-terra` | B1 Single-LLM (Cal.) | 0.563 [0.537, 0.590] | 0.238 | 0.116 | 0.755 | 0.642 | 0.226 | 0.024 | **1.30** |
| `gpt-5.6-terra` | B2 ProACT (Cal.) | 0.563 [0.537, 0.588] | 0.259 | 0.160 | 0.683 | 0.629 | 0.191 | 0.027 | 2.02 |
| `gpt-5.6-terra` | A4 Single-Combined | 0.581 [0.553, 0.609] | 0.280 | 0.135 | 0.683 | 0.646 | 0.222 | 0.026 | 6.10 |
| `gpt-5.6-terra` | A4 Advocate-Only | 0.630 [0.601, 0.659] | **0.361** | 0.114 | 0.602 | **0.711** | 0.318 | 0.027 | 6.74 |
| `gpt-5.6-terra` | **DIAL-Collab (Seq.)** | **0.637**$^{\ddagger}$ [0.605, 0.671] | 0.341 | **0.033** | 0.747 | **0.711** | **0.351** | **0.024** | 8.54 |

> 注：所有 SSES 方法（A4/DIAL）均实现 $41.6\%$ 输入 token 压缩；所有非 B0 方法共享相同的 $N_{\mathrm{val}} = 200$ 校准流程。$^{\dagger}$在 `gpt-5.4-mini` 上，`DIAL-Collab` 显著优于 `B1`（$p_{\mathrm{Holm}} = 0.018$）与 `B2`（$p_{\mathrm{Holm}} = 0.045$），与 `B0`/`SC@3`/`A4_advocate_only` 无显著优势（$p_{\mathrm{Holm}} \ge 0.174$）。$^{\ddagger}$在 `gpt-5.6-terra` 上，`DIAL-Collab` 显著优于 `B0`、`B1`、`B2` 与 `A4_single_combined`（均 $p_{\mathrm{Holm}} < 0.0001$），但与 `A4_advocate_only` 差异不显著（$\Delta = +0.007, p = 0.586$）。

**核心发现一：连续打分校准与证据板压缩贡献了最主要的时机增益。** 在 `gpt-5.6-terra` 上，未校准直接聊天存在严重的过度发言偏差（$\mathrm{FIR} = 0.513, \mathrm{ECE} = 0.441$，Macro-F1 仅 $0.447$）。仅替换为校准后的单次打分（`B1_single_llm` / `B2_proact`）即可拉回 $+0.116$ Macro-F1（$0.563$）并将 ECE 降低 $18\times$（$0.024$--$0.027$）。在此基础上引入第一阶段证据板（$41.6\%$ token 压缩）和单视角 `A4_advocate_only` 打分，Macro-F1 进一步跃升至 $0.630$（`terra`）与 $0.618$（`mini`），排序能力同步提升（`terra` 上 AUROC $0.642 \to 0.711$，AUPRC $0.226 \to 0.318$）。相反，让单次调用同时输出正反两分（`A4_single_combined`）在两档模型上均显著落后于单一视角打分，表明同一提示词内混杂“支持/反对”双重目标会削弱分数判别力。

**核心发现二：序列化交叉质询压低了误打断率，但在 Macro-F1 上相较单角色支持者趋于饱和。** 相比 `A4_advocate_only`，引入序列化 `Advocate→Skeptic` 质询（`DIAL-Collab`）将误打断率再压低 $2\times$--$3.5\times$（`terra`：$0.114 \to 0.033$；`mini`：$0.049 \to 0.024$），并在 `terra` 上取得最高 AUPRC（$0.351$）。但这一极度克制策略伴随漏检率上升（MIR 由 $0.602 \to 0.747$），导致 `DIAL-Collab` 在 `terra` 上对 `A4_advocate_only` 的 Macro-F1 增量不显著（$+0.007, p = 0.586$），而在 `mini` 上反而略低（$0.592$ vs. $0.618$，原始 $p = 0.026, p_{\mathrm{Holm}} = 0.174$）。值得注意的是，在 `gpt-5.4-mini` 上，支持者与质疑者**独立并行打分**（`DIAL_parallel`）取得了全组最佳排序表现（AUROC $= 0.686$，AUPRC $= 0.309$，SPEAK F1 $= 0.316$，ECE $= 0.018$），说明较弱骨干在看到支持者理由后容易出现过度否决，而并行独立打分更能保持信号多样性。

**核心发现三：连续边界支持零开销 FIR–MIR 操作点调节，但多阶段成本需权衡（见 [`fig2_w2s_pareto_cost.pdf`](figures/fig2_w2s_pareto_cost.pdf) 与表 2a）。** 针对用户关心的 `MIR = 0.747` 问题，表 2(a) 表明这并非排序能力不足，而是默认验证阈值偏向极低 FIR（$3.3\%$）的结果：在零额外 API 调用下将操作点调至 $(\lambda = 1.50, \tau = 0.60)$，即可在匹配 `A4_single_combined` 误打断率（$\mathrm{FIR} = 0.136$ vs. $0.135$）的同时将 MIR 骤降 $14.1$ 个百分点（$0.542$ vs. $0.683$，Macro-F1 $= 0.634$）；在 $(\lambda = 1.50, \tau = 0.05)$ 处则同时在 FIR（$0.448 < 0.513$）与 MIR（$0.265 < 0.313$）双指标上严格支配 `B0_direct`。同时，图 2(b) 清晰揭示了推理成本权衡：`A4_advocate_only` 以低 $21\%$ 的成本（$\$6.74$ vs. $\$8.54$/1k）即可复现 `DIAL-Collab` $98.9\%$ 的 Macro-F1。

---

### 5.2 跨模型家族与跨代泛化（NB10）

#### 表 2：匹配 FIR 帕累托工作点与 5 家族 6 模型跨家族泛化

**(a) 零开销 FIR–MIR 帕累托工作点（`gpt-5.6-terra`, $N = 2{,}000$）**

| 操作点 $(\lambda, \tau)$ | FIR $\downarrow$ | MIR $\downarrow$ | Macro-F1 $\uparrow$ | 对比意义 |
| :--- | :---: | :---: | :---: | :--- |
| 验证集默认校准 | 0.033 | 0.747 | **0.637** | 极低打扰（Min-FIR） |
| $(\lambda = 1.50, \tau = 0.60)$ | 0.136 | 0.542 | 0.634 | 匹配 FIR 下比 A4-SC 低 14.1pt MIR |
| $(\lambda = 1.25, \tau = 0.60)$ | 0.208 | 0.470 | 0.603 | 平衡召回工作点 |
| $(\lambda = 1.50, \tau = 0.05)$ | 0.448 | 0.265 | 0.498 | FIR 与 MIR 双轴严格支配 B0 Direct |

**(b) 跨模型家族（$N = 400$）与按 `sample_id` 严格对齐的历史对照$^*$（$N = 2{,}000$）**

| 模型骨干 | B0 $\to$ DIAL Macro-F1 | B0 $\to$ DIAL FIR | DIAL MIR | DIAL AUROC | $p_{\mathrm{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.6-terra` ($N=400$) | 0.432 $\to$ 0.648 | 0.542 $\to$ 0.034 | 0.725 | 0.714 | $<0.0001$ |
| `gpt-4o` ($N=400$) | 0.486 $\to$ **0.679** | 0.000 $\to$ 0.086 | 0.549 | 0.703 | $<0.0001$ |
| `DeepSeek-V4.1-Flash` ($N=400$) | 0.571 $\to$ 0.637 | 0.258 $\to$ 0.011 | 0.784 | 0.698 | 0.275 |
| `GLM-5.3-flash` ($N=400$) | 0.608 $\to$ 0.648 | 0.169 $\to$ 0.034 | 0.725 | 0.689 | 0.275 |
| `gpt-4.1-mini`$^*$ ($N=2000$) | 0.400 $\to$ 0.613 | 0.598 $\to$ 0.045 | 0.767 | 0.686 | $<0.0001$ |
| `gpt-4.1`$^*$ ($N=2000$) | 0.577 $\to$ 0.646 | 0.071 $\to$ 0.082 | 0.635 | **0.721** | $<0.0001$ |

> 注：在 $N=400$ 子集上，`gpt-5.6-terra` 与 `GLM-5.3-flash` 经阈值离散化后恰好落在相同的整数混淆矩阵（$\mathrm{TP}=14, \mathrm{FP}=12, \mathrm{FN}=37, \mathrm{TN}=337$），因而 Macro-F1/FIR/MIR 数值一致，但两者底层排序曲线不同（AUROC $0.714$ vs. $0.689$）。

如图 [`fig3_cross_family.pdf`](figures/fig3_cross_family.pdf) 与表 2(b) 所示，原始直接提示在不同模型家族上呈现出**双向失准**：`gpt-5.6-terra`（$\mathrm{FIR} = 0.542$）、`gpt-4.1-mini`（$0.598$）与 `DeepSeek-V4.1-Flash`（$0.258$）过度插话，而 `gpt-4o` 则完全沉默（$\mathrm{FIR} = 0.000$）。经验证集校准的 `DIAL-Collab` 将全部 6 个模型稳定收敛至 $1.1\%$--$8.6\%$ 的可控误打断区间，在所有 4 个原始偏差明显的模型上均取得高度显著的 Macro-F1 提升（$p_{\mathrm{Holm}} < 0.0001$）；而在原始直接聊天已较居中的 `DeepSeek-V4.1-Flash`（$+0.066$）与 `GLM-5.3-flash`（$+0.040$）上，增益方向一致但在 $N=400$ 下未过 Holm 校正（$p_{\mathrm{Holm}} = 0.275$）。

---

### 5.3 话语质量评测：简洁性与帮助性的权衡（NB10）

#### 表 3：When2Speak 金标 SPEAK 轮次（$N = 100$）盲审双裁判话语质量

| 骨干模型 | 方法 | Overall $\uparrow$ | Helpfulness $\uparrow$ | Conciseness $\uparrow$ | Appropriateness $\uparrow$ | 平均词数 | $p$（vs. Audited） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.4-mini` | B0 Direct | **8.239** | **8.182** | 8.137 | **8.739** | 69.1 | 0.0001 |
| `gpt-5.4-mini` | Solo Executor | 6.329 | 5.484 | 9.086 | 7.690 | **31.4** | 0.859 |
| `gpt-5.4-mini` | DIAL Audited | 6.343 | 5.530 | **9.136** | 7.753 | 31.8 | --- |
| `gpt-5.6-terra` | B0 Direct | **8.610** | **8.776** | 8.137 | **8.762** | 68.7 | 0.0004 |
| `gpt-5.6-terra` | Solo Executor | 7.917 | 7.514 | 8.908 | 8.559 | **38.4** | 0.083 |
| `gpt-5.6-terra` | DIAL Audited | 7.998 | 7.604 | **8.979** | 8.620 | 38.9 | --- |

表 3 报告了一项明确的负向发现：在固定“应当发言”的 $100$ 条金标轮次上，`Solo_Executor` 与 `DIAL_Collab_Audited` 在综合得分上均显著落后于自由生成的 `B0_direct`（`mini`：$6.343$ vs. $8.239$，$p = 0.0001$；`terra`：$7.998$ vs. $8.610$，$p = 0.0004$）。分项指标揭示了直接原因：面向职场克制场景设计的执行器提示词将回复长度压缩了近一半（$69 \to 32$--$39$ 词），虽显著提升了 Conciseness（$+0.84$ 至 $+1.00$），却大幅牺牲了开放群聊中所需的解释完整度（Helpfulness 下降 $1.17$--$2.65$ 分），且叠加了 LLM 裁判对较详尽回复的固有偏好。更关键的是，第三阶段发送前审计仅带来微弱且不显著的增量（`mini` $+0.014, p = 0.859$；`terra` $+0.081, p = 0.083$），表明后验审计无法弥补前置生成模板过度简略导致的信息缺失。工程上应将“时机门控”与“表达详略”彻底解耦。

---

### 5.4 多服务企业工作区：Official-8 与 PageMantle-Hard 对比（NB11 & NB12）

#### 表 4：Deepnote Official-8 真实工作区基准（$N = 8, \text{seed} = 42$，统一双裁判）

| 骨干模型 | 方法 | Overall (0--10) $\uparrow$ | Sil. Acc. $\uparrow$ | Act. Rec. $\uparrow$ | Writes | Zeros $\downarrow$ | 成本 (\$) $\downarrow$ | $p_{\mathrm{raw}}$ / $p_{\mathrm{Holm}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.4-mini` | B0 Official Direct | 2.625 | **1.00** | 0.429 | 0.38 | 4 | **0.016** | 0.125 / 1.00 |
| `gpt-5.4-mini` | B0 Prompt-Matched | 3.250 | **1.00** | 0.714 | 0.62 | 4 | 0.022 | 0.594 / 1.00 |
| `gpt-5.4-mini` | DIAL v1 (Flat) | 1.875 | **1.00** | 0.429 | 0.38 | 6 | 0.021 | 0.063 / 0.75 |
| `gpt-5.4-mini` | DIAL w/o Stage-3 Audit | **4.000** | **1.00** | **0.857** | 0.75 | 4 | 0.029 | 0.938 / 1.00 |
| `gpt-5.4-mini` | **DIAL-Collab Full** | 3.875 | **1.00** | **0.857** | 0.75 | **3** | 0.035 | --- |
| `gpt-5.4` | B0 Official Direct | **4.125** | 0.00 | **1.000** | 1.00 | **4** | 0.168 | 0.891 / 1.00 |
| `gpt-5.4` | B0 Prompt-Matched | 2.062 | 0.00 | 0.714 | 0.75 | 6 | **0.128** | 0.367 / 1.00 |
| `gpt-5.4` | DIAL v1 (Flat) | 2.562 | 0.00 | 0.857 | 0.88 | 5 | 0.218 | 0.531 / 1.00 |
| `gpt-5.4` | DIAL w/o Stage-3 Audit | 3.812 | **1.00** | **1.000** | 0.88 | **4** | 0.249 | 1.000 / 1.00 |
| `gpt-5.4` | **DIAL-Collab Full** | 3.750 | **1.00** | 0.857 | 0.88 | 5 | 0.225 | --- |
| `gpt-5.6-terra` | B0 Official Direct | 3.375 | 0.00 | **1.000** | 1.00 | 6 | **0.128** | 0.188 / 1.00 |
| `gpt-5.6-terra` | B0 Prompt-Matched | 4.875 | 0.00 | **1.000** | 1.12 | **2** | 0.155 | 0.711 / 1.00 |
| `gpt-5.6-terra` | DIAL v1 (Flat) | 3.625 | **1.00** | 0.857 | 0.75 | 4 | 0.148 | 0.094 / 1.00 |
| `gpt-5.6-terra` | DIAL w/o Stage-3 Audit | 4.562 | **1.00** | **1.000** | 1.00 | 4 | 0.208 | 0.375 / 1.00 |
| `gpt-5.6-terra` | **DIAL-Collab Full** | **5.625** | **1.00** | **1.000** | 1.00 | **2** | 0.245 | --- |
| *历史只读对照* | `gpt-4.1-mini` (B0 / PM) | 0.312 / 1.188 | 0.00 / 0.00 | 1.00 / 1.00 | --- | --- | --- | 只读 |
| *历史只读对照* | `gpt-4.1` (B0 / PM) | 0.000 / 1.438 | 0.00 / 0.00 | 0.29 / 0.43 | --- | --- | --- | 只读 |

> 注：所有评测回合垃圾广播（spam episodes）均为 $0$。在 $N = 8$ 样本量下，精确双侧符号翻转置换检验可达到的理论最小 $p$ 值为 $2 / 2^8 = 0.0078$，高于 12 组比较的 Holm 阈值（$0.05 / 12 = 0.0042$），因此 `Official-8` 本身缺乏多重假设检验统计功效。

#### 表 5：PageMantle-Hard 压力评测集（$N = 32$）三档缩放、组件消融与在线演化（NB12）

| 骨干模型 | 方法 / 消融 | Overall (0--10) $\uparrow$ | Sil. Acc. $\uparrow$ | Act. Rec. $\uparrow$ | Writes | Zeros $\downarrow$ | 成本 (\$) $\downarrow$ | $p_{\mathrm{perm}}$ / $p_{\mathrm{Holm}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt-5.4-mini` | B0 Direct Hard | 2.578 | 0.70 | 0.136 | 0.19 | 24 | **0.002** | 0.0001 / **0.0013** |
| `gpt-5.4-mini` | B0 Prompt-Matched | 2.891 | 0.50 | 0.409 | 0.44 | 22 | 0.003 | 0.0001 / **0.0013** |
| `gpt-5.4-mini` | DIAL w/o Stage-3 Audit | 7.281 | 0.80 | **0.955** | 0.72 | 7 | 0.011 | 0.928 / 1.000 |
| `gpt-5.4-mini` | **DIAL-Collab Full** | **7.344** | **0.90** | 0.864 | 0.62 | **5** | 0.012 | --- |
| `gpt-5.4` | B0 Direct Hard | 4.266 | 0.20 | 0.909 | 0.88 | 16 | **0.022** | 0.0002 / **0.0022** |
| `gpt-5.4` | B0 Prompt-Matched | 4.891 | 0.30 | 0.909 | 0.84 | 12 | 0.026 | 0.0013 / **0.0104** |
| `gpt-5.4` | A7 w/o Skill Routing | 6.969 | 0.60 | 0.955 | 0.81 | 8 | 0.065 | 0.381 / 1.000 |
| `gpt-5.4` | DIAL w/o Stage-3 Audit | 7.328 | 0.60 | **1.000** | 0.91 | 7 | 0.061 | 0.550 / 1.000 |
| `gpt-5.4` | DIAL-Collab Full (Static v0) | 7.609 | 0.60 | **1.000** | 0.84 | 6 | 0.074 | --- |
| `gpt-5.4` | **A4 Skeptic-Only Gate** | **8.438** | **1.00** | 0.955 | 0.72 | **4** | 0.054 | 0.308 / 1.000 |
| `gpt-5.4` | Reflexion [on Direct] (Online) | 4.859 | 0.50 | 0.864 | 0.75 | 14 | 0.032 | 0.0056 / **0.0392**$^{\ast}$ |
| `gpt-5.4` | DB-CSE [on DIAL] (Online v2) | 7.203 | 0.50 | **1.000** | 0.91 | 6 | 0.070 | 0.581 / 1.000$^{\star}$ |
| `gpt-5.6-terra` | B0 Direct Hard | 4.516 | 0.10 | **1.000** | 0.97 | 15 | **0.025** | 0.0003 / **0.0027** |
| `gpt-5.6-terra` | B0 Prompt-Matched | 4.891 | 0.10 | **1.000** | 0.97 | 13 | 0.026 | 0.0002 / **0.0022** |
| `gpt-5.6-terra` | DIAL w/o Stage-3 Audit | 7.266 | 0.50 | **1.000** | 1.03 | 7 | 0.057 | 0.519 / 1.000 |
| `gpt-5.6-terra` | **DIAL-Collab Full** | **7.641** | **0.60** | **1.000** | 1.00 | **6** | 0.065 | --- |
| *历史只读对照* | `gpt-4.1-mini` (B0 / PM / Full) | 1.00 / 1.14 / 4.55 | 0.1 / 0.1 / 1.0 | 0.77 / 0.68 / 0.68 | --- | --- | --- | 只读 |
| *历史只读对照* | `gpt-4.1` (B0 / Skep / Full) | 3.70 / 6.03 / 6.97 | 0.3 / 1.0 / 0.8 | 0.55 / 0.77 / 1.00 | --- | --- | --- | 只读 |

> 注：除注明外，所有 $p$ 值为对应行与同模型 `DIAL-Collab Full` 的配对置换检验（13 组 Holm 校正族）；$^{\ast}$为 `DB-CSE` 对比 `Reflexion`；$^{\star}$为 `DB-CSE` 对比 `Static v0`。

结合图 [`fig4_enterprise_realism.pdf`](figures/fig4_enterprise_realism.pdf) 与表 4--5，企业工作区实验呈现出四项清晰结论：

1. **按线程隔离与结构化门控在多频道噪声下带来大幅显著提升。** 在 `PageMantle-Hard` 全部三档 GPT-5 模型上，`DIAL-Collab Full` 均领先原始直接基线与提示词对齐基线 $+2.72$ 至 $+4.77$ 分，且全部通过 13 组 Holm 校正（$p_{\mathrm{Holm}} \le 0.0104$），严重零分失误率下降超过一半。仅对齐企业规范提示词（`B0_prompt_matched_direct`）仅能提升 $+0.31$--$+0.63$ 分，证实噪声多频道场景下的核心收益源于结构化的按线程隔离与门控，而非单纯提示词工程。
2. **Official-8 与 PageMantle-Hard 之间存在显著的“真实性落差”。** 在无脚本的 `Official-8` 上，所有方法绝对分值显著回落（图 4a）。虽然 `DIAL-Collab` 在全部三档模型上都达到了 $100\%$ 沉默准确率（正确避开 `task-03`），并在 `gpt-5.6-terra` 上取得最高分（$5.625$ vs. $4.875$ / $3.375$）且全面领先无隔离版本 `DIAL_v1_flat`（$+1.19$ 至 $+2.00$ 分），但在 `gpt-5.4` 上却略低于原生 `B0_official_direct`（$3.750$ vs. $4.125$），且 12 组比较全部未达 Holm 显著。这一落差既源于 `PageMantle-Hard` 的结构化干扰线程更契合线程隔离机制，也表明真实复杂任务的瓶颈往往落在下游多跳 SQL/工具推理而非单纯的门控决策。
3. **企业消融再次验证单角色门控的优势与发送前审计的失效。** 在 `gpt-5.4`（表 5、图 4b）上：
   - **仅质疑者门控（`A4_skeptic_only_gate`）取得全场最高分（$8.438$ vs. $7.609$，$p_{\mathrm{perm}} = 0.308$）**，沉默准确率达 $100\%$（$10/10$），零分回合降至 $4$ 次，且单回合成本降低 $27\%$（$\$0.054$ vs. $\$0.074$）。这与 `When2Speak` 上 `A4_advocate_only` 逼平完整审议高度呼应：与任务主导风险匹配的**单一校准角色**即可比肩甚至超越双角色序列化质询。
   - **Stage-3 发送前审计在全部 6 组企业对照中均无统计显著增益**（`PageMantle-Hard` $p_{\mathrm{perm}} \ge 0.519$；`Official-8` $p_{\mathrm{perm}} \ge 0.375$）。
   - **去掉 8 技能卡路由（`A7`）**导致得分下降 $-0.641$（$6.969$ vs. $7.609$，$p_{\mathrm{perm}} = 0.381$），提供温和但非决定性的归纳偏置。
4. **在线适应对照：底座架构决定绝对差距，短期规则演化未产生正向迁移。** 经过 24 任务在线流后，`DB-CSE` 在留出集上得分为 $7.203$，显著高于 `Reflexion` 的 $4.859$（$p_{\mathrm{Holm}} = 0.0392$）。然而对照各自的静态底座可以清楚看到：`Reflexion` 构建于 `B0_direct` 之上（$4.266 \to 4.859$，$+0.593$），而 `DB-CSE` 构建于 `DIAL` 静态底座 `v0` 之上（$7.609 \to 7.203$，$-0.406$，$p_{\mathrm{perm}} = 0.581$）。因此二者差距完全来自底座架构差异，而非 `DB-CSE` 的在线规则演化带来了额外泛化收益。

---

## 6 配套矢量插图索引

全部 4 张出版级矢量图已由 [`paper/generate_figures.py`](generate_figures.py) 自动生成并嵌入 [`paper/main.pdf`](main.pdf)：

1. **[`figures/fig1_framework.pdf`](figures/fig1_framework.pdf)**：DIAL-Collab 三阶段架构总览图（Stage 1 分流与 SSES $\to$ Stage 2 对抗边界与四级降级 $\to$ Stage 3 执行、审计与 DB-CSE）。
2. **[`figures/fig2_w2s_pareto_cost.pdf`](figures/fig2_w2s_pareto_cost.pdf)**：（a）`When2Speak` 零开销 FIR–MIR 帕累托操作前沿；（b）AUPRC 与未缓存推理成本（对数轴）效率前沿。
3. **[`figures/fig3_cross_family.pdf`](figures/fig3_cross_family.pdf)**：（a）5 家族 6 模型 Macro-F1 跨家族泛化对比；（b）双向发言偏差（过度发言 vs. 过度沉默）收敛至 $1\%$--$9\%$ 可控区间。
4. **[`figures/fig4_enterprise_realism.pdf`](figures/fig4_enterprise_realism.pdf)**：（a）三档 GPT-5 缩放与 `PageMantle-Hard` vs. `Official-8` 真实性落差；（b）`gpt-5.4` 完整组件消融与在线演化对比。
