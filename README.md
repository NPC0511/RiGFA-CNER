# RiGFA-CNER

**Risk Graph and Feedback Agent for Continual Named Entity Recognition**

基于语义风险图与反馈智能体的持续命名实体识别

![Status](https://img.shields.io/badge/Status-Research%20%26%20Design-orange)
![Task](https://img.shields.io/badge/Task-Continual%20NER-blue)
![Backbone](https://img.shields.io/badge/Backbone-RDP-2563eb)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5-7c3aed)

> **Research in progress.** 本项目目前处于模型设计与基线复现准备阶段。以下架构、公式、目录和实验路线描述拟实现的方法，并非已经完成的训练系统。暂未发布性能结果、模型权重或完整运行命令。

## Overview

RiGFA-CNER is a research framework under development for continual named entity recognition (CNER). Starting from RDP, it aims to combine external semantic knowledge from a frozen Qwen model with internal evidence from an incremental NER learner to estimate directed inter-class interference. A semantic risk graph guides relation-aware knowledge distillation, while a bounded feedback agent adapts protection policies across incremental tasks.

RiGFA-CNER 面向持续命名实体识别中的灾难性遗忘与背景类别语义偏移问题。项目以 [RDP](https://github.com/BladeDancer957/INER_RDP) 为基础，在不默认回放历史原始训练数据的条件下，研究如何预测新实体类别对旧类别的潜在干扰，并实施针对性的知识保护。

与仅依赖固定语义规则或统一蒸馏权重的方法不同，本项目计划将 Qwen 的外部语义先验、Teacher 的实际预测混淆和类别原型关系统一表示为定向风险图，再由反馈智能体根据训练观测更新后续任务的保护策略。

核心研究过程：

**Semantic Reasoning → Risk Modeling → Knowledge Preservation → Feedback Adaptation**

## 1. Motivation

在持续 NER 中，每个增量任务只学习当前新增的实体类别，旧实体与未来实体在当前训练标注中可能被归入背景类别 `O`。这种背景语义变化以及模型参数更新会导致旧知识遗忘。

本项目围绕三个待验证的研究问题展开：

1. **Risk prediction:** 新旧实体类别之间是否存在可以提前预测的异质性、定向干扰？
2. **Risk-guided learning:** 显式的类别对风险关系能否提供超越普通类别加权蒸馏的知识保护能力？
3. **Feedback adaptation:** 大语言模型辅助的反馈决策能否改进后续增量任务的知识保持策略？

语义相似性不等于实际遗忘风险。项目将通过无风险干预的 RDP 对照实验、真实类别干扰矩阵和独立开发验证回答上述问题，而不是预设风险分数必然有效。

## 2. Architecture

```mermaid
flowchart TD
    D["Current Task Data and Previous Checkpoint"]
    K["Entity Schema and Annotation Guidelines"]
    H["Historical Feedback Memory"]
    subgraph RDP["M1 - RDP Learner"]
        T["Frozen Teacher"]
        S["Trainable Student"]
        E["Teacher Confusion and Prototype Evidence"]
        L["RDP Objective with Relation-aware KD"]
        V["Validation and Retention Probes"]
    end
    subgraph QW["M2 - Qwen Semantic Reasoner"]
        Q["Independent Semantic Prior"]
        F["Feedback Reasoning"]
    end
    subgraph SRG["M3 - Semantic Risk Graph"]
        U["Evidence Validation and Fusion"]
        R["Directed Risk Graph"]
    end
    subgraph AG["M4 - Feedback Agent"]
        A["Bounded Action Policy"]
        C["Observation and Action Validation"]
        M["Updated Feedback Memory"]
    end

    D --> T
    D --> S
    D --> E
    T --> E
    K --> Q
    E --> U
    Q --> U
    U --> R
    R --> A
    H --> A
    A --> L
    T --> L
    S --> L
    L -->|Gradient Update| S
    S --> V
    T --> V
    A --> V
    V --> C
    R --> C
    H --> C
    C --> F
    F -->|Action Proposal| C
    C --> M
    S --> O["Best Student Checkpoint and BIO Predictions"]
    M -.-> N["Next Incremental Task"]
    O -.-> N

    classDef learner fill:#e9f1fb,stroke:#547aa5,color:#243e5a
    classDef reasoner fill:#f1eafb,stroke:#8c6ab8,color:#4e3673
    classDef graph fill:#e7f5ef,stroke:#25856c,color:#155b48
    classDef agent fill:#fcf1df,stroke:#bc8739,color:#74501c
    class T,S,E,L,V learner
    class Q,F reasoner
    class U,R graph
    class A,C,M agent
```

*Proposed architecture. Solid arrows represent within-task information flow; dashed arrows represent state passed to the next task.*

### 2.1 Core modules

| Module | Input | Output |
|---|---|---|
| **M1 — RDP Learner** | 当前任务数据、上一阶段模型、风险干预策略 | NER logits、模型证据、验证指标、checkpoint |
| **M2 — Qwen Semantic Reasoner** | 实体标注规范或合法反馈观测 | 结构化语义先验或行动建议 |
| **M3 — Semantic Risk Graph** | Qwen 先验、Teacher 混淆、原型关系 | 有向风险矩阵、证据及有效性标记 |
| **M4 — Feedback Agent** | 风险图、历史记忆、训练反馈 | 有界行动矩阵、更新后的记忆 |

Risk-guided Knowledge Distillation 是 RDP 的训练干预接口，不是额外的第五个一级模型。

Qwen、风险图及 Agent 的额外计算主要发生在训练阶段。设计目标是在推理时仅使用训练后的 NER Student。

## 3. Methodology

### 3.1 RDP Learner

保留原始 RDP 的 BERT 编码器、增量余弦分类器、Teacher–Student 框架、原型伪标签以及基础训练目标。

第一版只计划替换 logits KD 的聚合方式。其他损失、数据划分和 checkpoint 选择协议应尽量与原始 RDP 保持一致。

### 3.2 Qwen Semantic Reasoner

使用冻结的 [`Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 作为初始候选 LLM，提供两种独立接口：

- **Semantic reasoning:** 根据实体类别定义及标注规范分析语义重叠、上下文混淆和标注冲突，形成语义先验。
- **Feedback reasoning:** 根据合法训练观测、历史行动和允许的动作集合，提出后续保护策略建议。

Qwen 不直接执行 NER，不参与 Student 的反向传播，也不直接修改训练器参数。结构化输出需要校验、缓存和失败回退。

### 3.3 Multi-evidence Semantic Risk Graph

在增量任务 \(t\) 中，定义新类集合 \(N_t\)、旧类集合 \(O_t\)，构建有向加权二部图：

$$
G_t=(V_t,E_t,R_t),\quad
V_t=N_t\cup O_t,\quad
E_t=N_t\times O_t.
$$

边 \(n\rightarrow o\) 表示当前任务条件下，新类别 \(n\) 对旧类别 \(o\) 的潜在学习干扰，而非已经证明的因果关系。

风险图计划整合三类证据：

| Evidence | Source | Description |
|---|---|---|
| Semantic prior \(S\) | Qwen | 类别语义和标注规则的潜在冲突 |
| Soft confusion \(C\) | Frozen Teacher | 真实新类 token 获得的旧类预测概率 |
| Prototype relation \(P\) | Frozen Teacher features | 同一特征空间中的新旧类别原型关系 |

每条风险边保存原始证据、支持量、有效性掩码与融合结果。缺失证据不得等同零风险。

融合系数优先使用独立、合法的开发实验学习和验证；等权融合仅作为探索基线。没有充分监督时，不宣称风险是已校准的遗忘预测。

### 3.4 Relation-aware Knowledge Distillation

不同于将风险图折叠为单个旧类别权重，RiGFA-CNER 计划保留具体新旧类别对的关系。

设 \(\mathbf{p}_i^T\) 为 Teacher 对旧实体类型的概率，\(\mathbf{q}_i^S\) 为 Student 对新实体类型的概率，\(A_t\) 为 Agent 生成的行动矩阵：

$$
u_i=(\mathbf{q}_i^S)^\top A_t\mathbf{p}_i^T.
$$

对可信旧实体候选，根据 \(u_i\) 重新分配 token 级 KD 权重；门控失败的 token 保留原 RDP 蒸馏权重。用于权重计算的概率停止梯度传播。

第一版候选目标：

$$
\mathcal L=
\mathcal L_{CE}
+\lambda_s\mathcal L_{soft}
+\lambda_e\mathcal L_{entropy}
+\lambda_d\mathcal L_{RiskKD}.
$$

这里 RiskKD 替换原 logits KD，不重复叠加该损失。具体门控、归一化和强度参数须经过开发实验确定。

### 3.5 Feedback Agent

Feedback Agent 计划执行任务级闭环：

```text
Perception → Reasoning → Action → Reflection
      ↑                              │
      └────── Next-task Memory ──────┘
```

- **Perception:** 观测当前合法开发数据上的知识保持缺口、新类 F1、候选样本支持量及实际 KD 权重。
- **Reasoning:** 调用 Qwen 分析观测，提出受约束的策略建议。
- **Action:** 校验并执行 `strengthen`、`hold` 或 `relax`。
- **Reflection:** 保存实际行动、观测结果与有界类别保护系数，影响下一任务的行动矩阵。

风险预测矩阵 \(R_t\) 与实际行动矩阵 \(A_t\) 分开。干预后的观测结果不能直接当成无干预条件下的真实遗忘标签。严格设定下，旧知识保持使用当前开发集的固定 Teacher probes；该指标不等于有真实旧标签的 F1 遗忘量。

## 4. Repository Structure

以下为计划目录，实际文件将在各开发阶段逐步建立。

```text
RiGFA-CNER/
├── README.md
├── main_CL.py
├── config/
│   └── v2.yaml
├── datasets/                     # Local dataset preparation
├── docs/
│   └── CFNER_V2_DESIGN_PLAN.md    # Detailed research plan
├── src/
│   ├── model.py                  # RDP backbone
│   ├── dataloader.py
│   ├── trainer.py
│   ├── config.py
│   ├── utils.py
│   ├── contracts.py              # Shared data interfaces
│   ├── qwen_reasoner.py          # Semantic and feedback reasoning
│   ├── risk_graph.py             # Evidence fusion and graph construction
│   ├── risk_distillation.py      # Relation-aware KD
│   ├── feedback_agent.py         # Policy and memory
│   └── diagnostics.py           # Interference and forgetting analysis
├── scripts/
└── tests/
```

## 5. Development Roadmap

开发采用逐阶段实现、逐阶段验收的方式。全部新增模块均应具备独立开关，确保可消融和可回退。

| Phase | Objective | Acceptance criterion |
|---|---|---|
| 0 | Reproduce RDP | 固定代码版本与训练协议，建立可信基线 |
| 1 | Interference diagnostics | 得到真实混淆、遗忘及类别转移矩阵；不改变基线训练 |
| 2 | Model evidence | 实现同一 Teacher 空间的混淆与原型证据 |
| 3 | Qwen reasoning | 验证独立语义先验、输出校验和缺失回退 |
| 4 | Risk graph | 验证证据融合在独立开发任务上的预测价值 |
| 5 | Relation-aware KD | 验证具体风险边改变权重与梯度，并与简单对照比较 |
| 6 | Feedback agent | 验证跨任务记忆实际改变后续保护策略 |
| 7 | Full evaluation | 多设置、多随机种子、消融及效率分析 |

- [x] 确定研究方向与四模块总体架构
- [x] 完成第一版模型设计与分阶段实施计划
- [ ] 固定原始 RDP commit 并复现基线
- [ ] 完成动机实验和真实干扰矩阵
- [ ] 实现内部证据与 Qwen 语义模块
- [ ] 实现并验证风险融合与关系感知 KD
- [ ] 实现并验证 Feedback Agent
- [ ] 完成正式实验、消融及论文

详细数学定义、代码接口、35 项潜在性能退化因素及验收方案见设计计划 `docs/CFNER_V2_DESIGN_PLAN.md`（需将此前的设计文档加入该目录）。

## 6. Experiments

### 6.1 Planned datasets

| Dataset | Evaluation focus |
|---|---|
| CoNLL-2003 | 基础持续 NER 与类别干扰分析 |
| OntoNotes 5.0 | 多类别关系与增量设置 |
| i2b2 | 专业领域语义先验与知识保持 |

数据准备遵循相应数据集的许可与原始基线的划分协议。受限数据不随仓库分发。

### 6.2 Evaluation metrics

- Micro-F1 and Macro-F1
- Old-class, New-class and All-seen F1
- Average incremental F1
- Average forgetting and backward transfer
- Risk–forgetting correlation
- Training time, peak memory and inference cost

### 6.3 Key ablations

| Variant | Research question |
|---|---|
| RDP | 基础模型表现如何？ |
| Uniform KD | 增益是否仅来自整体蒸馏增强？ |
| Qwen-only risk | 外部语义先验是否有效？ |
| Model-only risk | 内部混淆与原型证据是否有效？ |
| Multi-evidence risk | 融合是否优于单一证据？ |
| Class-only / competition-only KD | 是否只需类别权重或 token 竞争程度？ |
| Edge-permuted KD | 具体类别对关系是否具有独立价值？ |
| Static policy / rule controller | 反馈与 Qwen 决策是否有额外价值？ |
| RiGFA-CNER | 完整模型的联合效果如何？ |

### 6.4 Results

No verified RiGFA-CNER results are available yet. 实验结果将在基线复现和各阶段验证完成后发布。

最终报告应使用一致的评价口径、训练预算、类别顺序及随机种子，包含困难设置与负面结果，而不只展示最高 F1。

## 7. Getting Started

当前应先从官方 RDP 仓库获取并复现基础模型：

```bash
git clone https://github.com/BladeDancer957/INER_RDP.git
cd INER_RDP
git rev-parse HEAD
```

以上命令仅用于获取和识别原始 RDP 代码版本，**不是 RiGFA-CNER 的安装或训练命令**。正式开发前应固定基线 commit，按 [RDP 官方说明](https://github.com/BladeDancer957/INER_RDP) 准备环境和数据。

RiGFA-CNER 的依赖版本、配置文件、训练入口和复现脚本将在相应模块实现并测试后补充。暂不提供未经验证的 `pip install` 或完整模型训练命令。

## 8. Research Principles

- **Reproducibility:** 保留原 RDP 基线，新增模块必须有独立实验与数值一致性测试。
- **Evidence-based risk:** 不将 Qwen 的语义评分直接视为真实遗忘概率。
- **No test leakage:** 禁止使用测试集进行风险校准、模型选择或 Agent 决策。
- **Reliable intervention:** 统计 Teacher 可靠性、保护覆盖和实际 KD 强度，控制新旧知识的稳定性与可塑性。
- **Bounded feedback:** Agent 只在明确动作空间内行动，记忆更新必须可审计。
- **Honest reporting:** 区分设计、已实现功能、真实实验结果及经过验证的学术贡献。

## 9. References and Acknowledgements

RiGFA-CNER 计划在以下公开研究基础上开展。相关文献是设计依据和比较对象，不代表本项目已直接移植其全部方法或验证新增公式。

1. Zhang et al. **Task Relation Distillation and Prototypical Pseudo Label for Incremental Named Entity Recognition.** CIKM 2023. [Paper](https://arxiv.org/abs/2308.08793) · [Code](https://github.com/BladeDancer957/INER_RDP).
2. Phan et al. **Class Similarity Weighted Knowledge Distillation for Continual Semantic Segmentation.** CVPR 2022. [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Phan_Class_Similarity_Weighted_Knowledge_Distillation_for_Continual_Semantic_Segmentation_CVPR_2022_paper.html).
3. Zhang et al. **Continual Named Entity Recognition without Catastrophic Forgetting.** EMNLP 2023. [Paper](https://aclanthology.org/2023.emnlp-main.509/).
4. Dong et al. **Heterogeneous Forgetting Compensation for Class-Incremental Learning.** ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Dong_Heterogeneous_Forgetting_Compensation_for_Class-Incremental_Learning_ICCV_2023_paper.html).
5. Yao et al. **ReAct: Synergizing Reasoning and Acting in Language Models.** ICLR 2023. [Paper](https://arxiv.org/abs/2210.03629).
6. Shinn et al. **Reflexion: Language Agents with Verbal Reinforcement Learning.** NeurIPS 2023. [Paper](https://arxiv.org/abs/2303.11366).
7. Qwen Team. **Qwen2.5-1.5B-Instruct.** [Model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

感谢 RDP、Qwen 及相关持续学习研究的作者提供的公开成果。本项目的风险融合、关系感知 KD 和反馈策略属于待验证的研究设计。

## 10. License

RiGFA-CNER 的许可证尚待确定。公开发布前需核查原始 RDP 代码、第三方依赖、模型权重及数据集的许可条件，保留所要求的版权声明和归属信息。
