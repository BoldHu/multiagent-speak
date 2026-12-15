# 命名与符号表（Naming & Notation）

> 适用范围：`main.tex` 正文、表格、图注，以及 `generate_figures.py` 中的图内标签。
> 状态：全部条目已定稿（2026-12-09）。
> 排版规则：所有名称按正文字体排版（必要时用斜体），删除 `\textsc`、`\texttt`、`\textbf` 等区分命令；原 `\dial`、`\wtwos`、`\pmhard`、`\offeight` 宏改为输出纯文本。

---

## 1 我们的方法

| 旧名 | 新名 | 说明 |
|---|---|---|
| `\textsc{DIAL-Collab}`、DIAL-Collab (Seq.)、DIAL-Collab Full、DIAL Full、Calibrated DIAL-Collab、DIAL Audited、`DIAL_Collab_Audited`、DIAL-Collab Full (Static v0)、DIAL-Collab Full (v0)、DIAL base | **DIAL-Collab** | 唯一的方法名，正文字体，不再带 Seq.、Full、Static、v0、Audited 等后缀。 |
| DIAL 全称 | **D**ecision-**I**nformed **A**dversarial **L**adder | Decision-Informed 对应消息分诊，Adversarial 对应 Advocate 与 Skeptic 的打分差，Ladder 对应四级发言梯度。Collab 指多角色协作，不作缩写。 |
| DIAL_parallel、DIAL-Parallel、Par（仅 GPT-5.4-mini） | **DIAL-Collab**（表 1 的 GPT-5.4-mini 行） | Advocate 与 Skeptic 各自独立打分。表注写明："On GPT-5.4-mini, the Advocate and the Skeptic score independently." 正文不展开。 |
| GPT-5.4-mini 上的 DIAL-Collab (Seq.) | **with Cross-Examination** | 保留在表 1 中作为变体，Skeptic 看到 Advocate 的分数和理由后打分。数字不变。 |
| 其他所有实验中的 Sequential 配置 | **DIAL-Collab** | GPT-5.6-terra、跨模型族、话语质量、两个企业基准均为此配置。Method 按此配置描述。 |

**表 1 处理方案 A（已定）的连带影响：**
- 摘要、引言、结果和结论中引用 GPT-5.4-mini 上 DIAL-Collab 的数字时，一律使用 Parallel 行（Macro-F1 0.610、FIR 0.095、AUROC 0.686、AUPRC 0.309、ECE 0.018、\$4.45/1k）。
- 原文 "FIR 2.4%–3.3%"、"Advocate-Only 在 mini 上优于 DIAL-Collab（p_Holm=0.174）" 等说法来自 Sequential 行，改写时需改为指向 with Cross-Examination 或删掉；表 1 脚注 † 中的显著性检验也是针对 Sequential 行的，需保持与对应行一致。
- 图 2b 的 mini 点：Par → DIAL-Collab，Collab → with Cross-Examination。

## 2 对比方法（他人方法，用原论文名称）

| 旧名 | 新名 | 说明 |
|---|---|---|
| `B0_direct`、B0 Direct (Uncal.)、Direct Chat (B0)、B0 Direct (terra)、B0 | **Direct** | When2Speak 上指未校准的二元发言提示。 |
| `B0_official_direct`、B0 Official Direct、`B0_direct_hard`、B0 Direct Hard、PM-Hard: B0 Direct、Official-8: B0 Direct | **Direct** | 企业基准上指 Agent Initiative Benchmark 官方的 ReAct 直接基线。两个企业基准用同一个名字，在 Setup 中按基准分别定义一次。 |
| `B0_prompt_matched_direct`、B0 Prompt-Matched、B0_PM、PM | **Prompt-Matched Direct** | Direct 加上与 DIAL-Collab 相同的工作规范提示。 |
| `B0_direct_sc3`、B0 Direct SC@3 (Cal.)、SC@3 | **Self-Consistency** | 原论文名称（Wang et al., 2023）。采样数 3 写在 Setup 中。 |
| `B2_proact`、B2 ProACT (Cal.)、ProACT | **ProACT** | 原论文名称（Yang et al., 2026）。 |
| Reflexion、Reflexion [on Direct]、Reflexion [Direct base] | **Direct + Reflexion** | 原论文名称（Shinn et al., 2023）。 |
| When2Speak SFT+RL (8B)\*（图 2a） | **Llama-3.1-8B (SFT+RL)** | 取自 When2Speak 原论文（Nama et al., 2026），图注中注明来源。 |
| GPT-4o Zero-Shot\*（图 2a） | **GPT-4o (Zero-Shot)** | 同上，取自原论文。 |

## 3 自有变体与消融

| 旧名 | 新名 | 类型 | 说明 |
|---|---|---|---|
| `B1_single_llm`、B1 Single-LLM (Cal.)、B1 Single-Gate (Cal.)、B1、B1 Single-Gate (terra) | **Calibrated Single-Gate** | 自有基线 | 单次调用输出一个发言置信度，再做验证集校准。在 Jev 和 LLM 上是同一方法，统一一个名字。 |
| `A4_single_combined`、A4 Single-Combined、A4 Combined、A4-SC、Comb | **Combined-Role** | 自有变体 | 一次调用同时输出 s<sub>adv</sub> 与 s<sub>skep</sub>。 |
| `A4_advocate_only`、A4 Advocate-Only、Adv、Advocate-only | **Advocate-Only** | 自有变体 | 只运行 Advocate。 |
| `A4_skeptic_only`、`A4_skeptic_only_gate`、A4 Skeptic-Only (Gate)、Skep | **Skeptic-Only** | 自有变体 | 只运行 Skeptic。When2Speak 与 CoWork-Speak 中同名。 |
| `DIAL_v1_flat`、DIAL v1 (Flat) | **w/o Thread Isolation** | 消融 | 与 DIAL-Collab 的唯一区别是不按讨论串拆分（已确认）。 |
| `DIAL_Collab_no_stage3_audit`、DIAL w/o Stage-3 Audit、`Solo_Executor`、Solo Exec.、Solo Executor | **w/o Response Audit** | 消融 | 话语质量实验中的 Solo Executor 就是去掉审计的 DIAL-Collab，与企业实验同名。 |
| `A7 w/o Skill Routing` | **w/o Task Guidelines** | 消融 | 去掉按任务类型加载的指南（原 skill card）。 |
| DB-CSE [on DIAL] (v2)、DB-CSE [DIAL base]、online DB-CSE | **DIAL-Collab + Online Guideline Update** | 自有变体 | 在线更新任务指南及其参数，对应原 DB-CSE。 |

> 名称中去掉 A4、A7、B0、B1、B2、v0、v1、v2 等编号和所有下划线。表格中不再用 (Cal.)/(Uncal.) 后缀，改在表注中说明 "All methods except Direct are calibrated on the validation split"。

## 4 数据集、基准与划分

| 旧名 | 新名 | 说明 |
|---|---|---|
| `\textsc{When2Speak}`、`\wtwos`、W2S | **When2Speak** | 原论文名称。 |
| `\offeight`、Official-8、Deepnote Official-8、Deepnote's 11-service benchmark | **Agent Initiative Benchmark** | 采用开源发布名（Deepnote，github.com/deepnote/agent-initiative-benchmark），全文不加缩写。 |
| `\textsc{PageMantle}`（运行环境） | **PageMantle** | 原发布中的模拟公司环境名，只用于指代运行环境。 |
| `\pmhard`、PageMantle-Hard、PM-Hard | **CoWork-Speak** | 我们构建的 56 任务多频道评测集。 |
| task-03 | the silence-trap task | 正文不用任务编号；task-07、task-08 同理，按任务类型称呼。 |
| validation split ($N_{val}$=200) | validation split | |
| cross-family pilot split ($N$=400) | cross-family subset | 去掉 pilot。 |
| main test split ($N$=2,000) | test split | |
| $N$=100 gold SPEAK turns | response-quality subset | |
| held-out evaluation tasks (32) / online streaming tasks (24, 3 waves) | evaluation set / online stream | |
| Legacy Ref.、read-only legacy runs | earlier-generation reference | 删除 read-only 等工程用语。 |

## 5 模型

正文、表格、图中统一使用下列写法，不再使用 mini、terra、5.4-m、5.6-t、4.1-mini、DeepSeek-V4.1-F 等简写。

| 旧名 | 新名 |
|---|---|
| `gpt-5.4-mini`、mini、5.4-m | GPT-5.4-mini |
| `gpt-5.4`、5.4 | GPT-5.4 |
| `gpt-5.6-terra`、terra、5.6-t | GPT-5.6-terra |
| `gpt-4o` | GPT-4o |
| `gpt-4.1`、4.1 | GPT-4.1 |
| `gpt-4.1-mini`、4.1-mini | GPT-4.1-mini |
| `DeepSeek-V4.1-Flash`、DeepSeek-V4.1-F、DeepSeek-V4.1 | DeepSeek-V4.1-Flash |
| `GLM-5.3-flash` | GLM-5.3-Flash |
| `jev-latest`、TypeSafe Jev | Jev（首次出现写 Jev decision model），不出现 API 版本后缀 |

## 6 指标

| 旧名 | 新名 | 首次出现时的全称 |
|---|---|---|
| Macro-F1、Macro F1 | Macro-F1 | |
| SPEAK F1、SPK F1 | Speak F1 | F1 on the Speak class |
| FIR | FIR | False Interruption Rate = FP/(FP+TN) |
| MIR | MIR | Missed Intervention Rate = FN/(FN+TP) |
| AUROC | AUROC | area under the ROC curve |
| AUPRC、precision–recall area | AUPRC | area under the precision–recall curve |
| ECE | ECE | Expected Calibration Error（10 bins） |
| \$/1k、Cost (\$/1k turns) | Cost (\$/1k turns) | uncached inference cost per 1,000 turns |
| Overall、Help.、Conc.、Appr.、Wds | Overall、Helpfulness、Conciseness、Appropriateness、Words | 表内空间不足时缩写在表注中定义 |
| Overall (0–10)、Dual-Judge Overall Score | Overall score | 官方 0–10 评分标准 |
| Sil. Acc. | Silence Accuracy | |
| Act. Rec. | Action Recall | |
| Writes | Writes | 每个任务的平均写操作次数 |
| Zeros、zero-score episodes | Zero-score tasks | |
| Holm–Bonferroni、Holm step-down | Holm correction | Holm (1979) |
| blinded cross-family dual judge | dual judge | GPT-5.4 + DeepSeek-V4.1-Flash，首次出现说明盲评和跨模型族 |
| speak-bias | speak bias | 定义为不经校准直接询问时系统性过度发言或过度沉默的倾向 |

## 7 模块、阶段与内部术语

| 旧名 | 新名 | 说明 |
|---|---|---|
| Stage 1: Decision-Change Triage and Symmetric Evidence Slate | Stage 1: Evidence Selection | |
| Stage 2: Calibrated Adversarial Margin Gating and Four-Tier De-escalation | Stage 2: Advocate–Skeptic Gating | |
| Stage 3: Execution, Pre-Delivery Auditing, and Online Skill Evolution | Stage 3: Response Generation | |
| decision-change triage、lightweight message-level triage model | message triage / triage model | |
| SSES、Symmetric Shared Evidence Slate、Balanced Evidence Slate、compressed evidence slate | **shared evidence set** | 选出的一小组消息，所有角色看到同一份。"symmetric" 仅在说明同时保留发言线索和沉默线索时用一句话描述。 |
| SHA-256 digest、hash-verified、evidence symmetry invariant、cryptographically hashed | 删除 | 工程细节（准则 3）。 |
| Fast-Silence Short-Circuit | early silence exit | |
| Balanced Pruning | 并入 shared evidence set 的描述 | |
| Stage-1.5 Read-Only Recon、bounded read-only reconnaissance | read-only lookup | 企业环境中，开始打分前做的少量只读工具查询。 |
| skill category、eight enterprise skill categories | task type（8 类：find, explain, analyze, check, diagnose, decide, coordinate, guard，外加 none） | |
| skill prior、recency-weighted skill priors | task-type distribution | |
| recommended skill $\hat{k}$、routed skill card | predicted task type | |
| skill card、Dual-Boundary Skill Card | **task guideline** | 每个任务类型一份，写明应核实的内容和应克制的边界。 |
| skill routing | guideline selection | |
| DB-CSE、Dual-Boundary Contextual Skill Evolution、online skill evolution、online rule rewriting | **online guideline update** | |
| escrow gate、buffered historical anchors | 删除，不保留任何概括句 | |
| enterprise discipline rules | workplace rules | |
| Advocate / Skeptic | Advocate / Skeptic | 角色名，正文字体，不加 emph/texttt。 |
| Executor | Executor | |
| Pre-Delivery Skeptic-Auditor、Stage-3 Auditor、Stage-3 audit | **response audit** / Auditor | |
| adversarial margin gating、differential margin | margin gating / intervention margin $\Delta_t$ | |
| epistemic disagreement index、epistemic tension | **role tension** $\kappa_t$ | 见 §10。 |
| four-tier de-escalation ladder | four-level response ladder / de-escalation | |
| Uniform Validation-Set Calibration | validation calibration | |
| zero-API-call FIR–MIR operating frontier | FIR–MIR trade-off curve | 由已保存的测试分数扫描阈值得到，不需额外调用。 |
| Matched-FIR Sweep、Val-Cal. (def.) | operating-point sweep；validation-selected | |
| Diagnostic Gate Variants | gate variants | |

## 8 PageMantle-Hard 候选名称（已定：CoWork-Speak，以下仅存档）

该评测集包含 32 个评测任务（22 个需行动、10 个跨服务沉默陷阱）和 24 个在线任务。每个任务在目标讨论串之外插入两个已解决的干扰讨论串。

| 候选 | 含义 | 评价 |
|---|---|---|
| **Where2Speak**（推荐） | 与 When2Speak 对应：When2Speak 问何时发言，本集问在哪个讨论串、以什么范围发言，或者是否不发言。 | 风格与 When2Speak 一致，突出多频道干扰下的位置选择。 |
| **CrossTalk** | 英文中意为串线、多路谈话互相干扰，对应干扰讨论串。 | 简短好记；不直接体现沉默判断。 |
| **MINT** | Multi-thread INTervention benchmark。 | 合理缩写；信息量适中。 |
| **DecoyDesk** | 带有干扰讨论串的模拟工作台。 | 直观；略口语化。 |
| **PageMantle-Decoy** | 保留与 PageMantle 环境的来源关系，标明核心难点是干扰讨论串。 | 来源清楚；和原 benchmark 名称容易混淆。 |

## 9 决策记录（全部已定）

1. 表 1 采用方案 A：GPT-5.4-mini 行用 Parallel 数据并在表注披露，Sequential 行保留为 with Cross-Examination。
2. DIAL = Decision-Informed Adversarial Ladder。
3. 方法名写 DIAL-Collab。
4. Official-8 改用开源名 Agent Initiative Benchmark，不加缩写。
5. PageMantle-Hard 改名 CoWork-Speak。
6. 单次调用双分数变体叫 Combined-Role。
7. DIAL v1 (Flat) 改为 w/o Thread Isolation。
8. 模型与外部参考点：GLM-5.3-Flash、Jev、Llama-3.1-8B (SFT+RL)、GPT-4o (Zero-Shot)。
9. early silence exit 按代码修正；$\theta_{\mathrm{adv}}$ 在 Method 中定义，Setup 中取值 0.35。
10. 删除 escrow gate，不保留概括句。

---

## 10 符号表

### 10.1 下标规则
- 描述性下标用正体小写：$s_{\mathrm{adv}}$、$\theta_{\mathrm{rel}}$、$N_{\mathrm{val}}$。
- 索引下标用斜体：$t$（时间步）、$i$（消息）、$k$（任务类型）。
- 专有名词保留首字母大写：$p_{\mathrm{Holm}}$。
- 同一概念只用一个符号，例如同一组 margin 阈值都用 $\tau$ 加下标。
- 每个符号在首次出现处定义。正文删除不再使用的符号。

### 10.2 符号对照

| 旧符号 | 新符号 | 定义 | 备注 |
|---|---|---|---|
| $t$ | $t$ | 当前决策步 | |
| $m_i$、$\mathcal{H}_t=\{m_1,\dots,m_t\}$ | 不变 | 第 $i$ 条消息；截至 $t$ 的消息历史 | |
| $\mathcal{T}$（工具集） | 删除，改用文字 | | 与评测温度 $T$ 易混。 |
| $a_t \in \{\texttt{SILENT},\texttt{DM},\texttt{THREAD},\texttt{CHANNEL}\}$ | $a_t \in \{\text{Silent}, \text{DM}, \text{Thread}, \text{Channel}\}$ | 第 $t$ 步的动作 | 状态名用正文字体，见 §11。 |
| $r_t$ | $r_t$ | 当 $a_t \neq$ Silent 时生成的回复 | |
| $p_{\mathrm{dc}}(m_i)$ | $p_{\mathrm{rel}}(m_i)$ | 消息 $m_i$ 改变发言决策的概率 | rel = decision relevance。 |
| need_signal（原文未定义） | $p_{\mathrm{need}}(m_i)$ | triage 模型估计的消息 $m_i$ 表达未满足需求的概率 | |
| $\theta_{\mathrm{skip}}$、$\theta_{\mathrm{need}}$ | $\theta_{\mathrm{rel}}$、$\theta_{\mathrm{need}}$ | early silence exit 的两个阈值（Setup 中给值：0.15、0.25） | 按代码修正：当最新消息满足 $p_{\mathrm{rel}}(m_t) < \theta_{\mathrm{rel}}$，且活跃窗口内 $\max_i p_{\mathrm{need}}(m_i) < \theta_{\mathrm{need}}$ 时，直接输出 Silent。原文的“窗口最大 $p_{\mathrm{dc}}$”有误。 |
| $\theta_{\mathrm{recon}}=0.45$ | 删除 | | 代码中按讨论串隔离的版本对所有保留讨论串都做 read-only lookup，不使用该阈值。 |
| （新增） | $E_t$、$\mathcal{W}_t$ | early silence exit 条件；近期消息窗口 | |
| （新增） | $\tilde{\ell}_t$、$d_t$ | 降级前的层级；降级步数 | 替代原 $L_{\mathrm{raw}}$。$\ell_t$ 为最终层级。 |
| Skeptic channel cap threshold 0.60 | $\theta_{\mathrm{skep}}$ | Skeptic 限制层级所需的最低置信度 | |
| $K_{\mathrm{slate}}$ | $K$ | shared evidence set 的消息数上限 | 与索引 $k$ 不冲突，正文只出现一次。 |
| $\mathcal{S}_t$ | $\mathcal{E}_t$ | 第 $t$ 步的 shared evidence set | E = evidence，与新名称一致。 |
| $\mathcal{I}_t$ | $\mathcal{I}_t$ | $\mathcal{E}_t$ 中消息的索引集合 | |
| $p(k \mid m_i)$ | 不变 | triage 模型给出的消息任务类型分布 | |
| $\pi_t(k)$（skill prior） | $\pi_t(k)$ | 按时间衰减和决策相关性加权的任务类型分布 | |
| $\beta=0.85$、$\varepsilon$ | 不变 | 时间衰减系数；防止除零的小常数 | |
| $h(\mathcal{S}_t)$ | 删除 | | 哈希属工程细节。 |
| $s_{\mathrm{adv}}$、$s_{\mathrm{skep}}$ | 不变 | Advocate 给出的发言需求分；Skeptic 给出的克制分；取值 $[0,1]$ | |
| $c_{\mathrm{adv}}$（evidence claim） | 删除，用文字描述 | | 后文不再使用。 |
| $\hat{k}$ | $\hat{k}$ | Advocate 预测的任务类型 | |
| minimum effective channel；$c_{\max}$ | $\ell_{\mathrm{adv}}$；$\ell_{\mathrm{skep}}$ | Advocate 建议的最低层级；Skeptic 可接受的最高层级 | 统一用层级符号 $\ell$，消除与 $c_{\mathrm{adv}}$ 的混用。 |
| $L_{\mathrm{raw}} \in \{1,2,3\}$ | $\ell_t \in \{1,2,3\}$ | 降级前的层级（1 = DM，2 = Thread，3 = Channel） | |
| $\delta_k$、$\gamma_k$ | 不变 | 任务类型 $k$ 的 margin 偏移和降级偏置；静态设置下为 0 | |
| $\lambda$ | 不变 | Skeptic 分数的权重（对打扰的厌恶程度） | |
| $\Delta_t = s_{\mathrm{adv}} - \lambda s_{\mathrm{skep}} - \delta_k$ | 不变，称 **intervention margin** | | |
| $U_t = \min(s_{\mathrm{adv}}, s_{\mathrm{skep}})$，"epistemic disagreement index" | $\kappa_t = \min(s_{\mathrm{adv}}, s_{\mathrm{skep}})$，称 **role tension** | 两个角色同时给出高分时取值才高：发言理由和克制理由都强。它不度量认知不确定性，也不等于两分之差。 | 推荐表述："$\kappa_t$ is high only when the Advocate and the Skeptic both score high, i.e., when there are strong reasons both to speak and to stay silent." |
| $\tau_{\mathrm{dis}}=0.55$ | $\tau_{\kappa}$ | 触发降级的 role tension 阈值 | |
| $\theta_{\mathrm{floor}}$、Skeptic 触发门槛 0.35 | $\theta_{\mathrm{adv}}$ | 触发 Skeptic 评估的最低 Advocate 分数；$s_{\mathrm{adv}} < \theta_{\mathrm{adv}}$ 时直接输出 Silent | Method 中只给定义；Setup 中给值 $\theta_{\mathrm{adv}}=0.35$（按原文）。 |
| $\tau_{\mathrm{dm}} < \tau_{\mathrm{thread}} < \tau_{\mathrm{channel}}$ | 不变 | 由 margin 映射到三个层级的分界点 | |
| $\tau$（单分数门控阈值） | $\tau$ | 单分数方法的发言阈值；在 DIAL-Collab 中即 $\tau_{\mathrm{dm}}$ | 正文说明二者关系，避免两个名字指同一个量。 |
| $P(y{=}1\mid\Delta_t)=\sigma(a\Delta_t+b)$ | $\sigma(w\Delta_t+b)$ | Platt 校准，$w,b$ 在验证集上拟合 | $a$ 与动作 $a_t$ 冲突，改为 $w$。 |
| $N_{\mathrm{val}}$ | 不变 | 验证集大小 | |
| $\eta_{\mathrm{fp}}$、$\eta_{\mathrm{fn}}$、$\eta_{\mathrm{sc}}$ | $\eta_{\mathrm{fp}}$、$\eta_{\mathrm{fn}}$、$\eta_{\mathrm{scope}}$ | 误发言、漏发言、发言范围过大时的更新步长 | |
| $\mathbb{I}_{\mathrm{FP}}$、$\mathbb{I}_{\mathrm{FN}}$、$\mathbb{I}_{\mathrm{overscope}}$ | $\mathbb{I}_{\mathrm{fp}}$、$\mathbb{I}_{\mathrm{fn}}$、$\mathbb{I}_{\mathrm{scope}}$；通用指示函数 $\mathbb{I}[\cdot]$ | 对应事件的指示函数 | 下标与 $\eta$ 一致；为免新增宏包，沿用 $\mathbb{I}$。 |
| $T=0.0$ | $T$ | judge 的解码温度 | |
| $p_{\mathrm{raw}}$、$p_{\mathrm{perm}}$、$p_{\mathrm{Holm}}$ | $p$、$p_{\mathrm{Holm}}$ | 未校正 / Holm 校正后的 $p$ 值 | $p_{\mathrm{raw}}$ 与 $p_{\mathrm{perm}}$ 指同一类量，统一为 $p$；检验类型在表注中说明。 |
| $\alpha=0.05$ | 不变 | 显著性水平 | |

## 11 状态与标签名

| 旧名 | 新名 |
|---|---|
| `SPEAK` / `SILENT`（When2Speak 标签） | Speak / Silent |
| `SILENT`、`DM`、`THREAD`、`CHANNEL` | Silent、DM、Thread、Channel |
| `DM_NUDGE`、`THREAD_BRIEF`、`CHANNEL_INTERVENE` | 并入上一行：DM、Thread、Channel（只保留一套层级名） |
| APPROVE / REVISE / VETO（Auditor 输出） | approve / revise / veto，正文小写普通词 |
| TP、FP、FN、TN | TP、FP、FN、TN（定义 FIR/MIR 时一并给出） |
