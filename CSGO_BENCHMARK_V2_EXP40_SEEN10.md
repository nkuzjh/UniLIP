# CSGO Benchmark v2：exp39 αloc=2 与 exp40 Seen-10 Stage 2 消融

**2026-12-19 P0 后续。** [标准 U2 两节点梯度实测](CSGO_BENCHMARK_V2_GRADIENT_DIAGNOSTICS.md#exp40-u2-p0-20261219)已完成。[U2_decay、U4、U5 的配置和运行方式](#exp40-u2-next-20261219)已准备，三组均未启动。

**2026-12-19 结果同步。** 两组 U2 的 local4000／7550 test 三项及 `exp40_s2_both` 的 final 生成结果已补齐。[进度与简表](#实验进度与结果记录) · [梯度路径对比与后续实验](#exp40-u2-results-20261219)

**2026-12-02 对照口径。** 累计约 19550 步的无辅助联合对照采用单阶段 `exp39@19550`（主 αloc=4）。loc-only、gen-only 和两阶段方法按实际累计步数比较，允许使用各自的学习率和 scheduler。两阶段的模型初始化及优化器重置按各实验记录，差值反映整条训练路线的效果。此前提出的 `exp39@12000` 无辅助 Stage 2 对照已从后续训练计划中移除。检验 aux-loc 反传路径时，直接对照为相同来源和相同调度的标准 `exp40_s2_U2`。[同预算最终 test 表](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112) · [已有权重的梯度实测](CSGO_BENCHMARK_V2_GRADIENT_DIAGNOSTICS.md#aux-loc-paths-20261202)

<a id="exp40-s2-u2-imageonly"></a>

## 2026-12-03　exp40_s2_U2_imageonly 梯度路由消融

本组与 `exp40_s2_U2` 直接配对。模型根据 radar、pose 和指令生成两张候选 FPV，内部定位评价器根据候选图打分。标准 U2 允许这个损失同时通过生成图像和评价器本身更新共享参数。`aux_loc_gradient_mode: image_only` 仅保留前一条路径，用于检验让生成器承担辅助定位误差的效果。跨路线的无辅助对照为 `exp39@19550`。[实验配置](csgo_configs/exp40_s2_U2_imageonly.yaml) · [可执行命令](record.md#exp40-s2-u2-imageonly)

两个候选沿用标准 U2 的 flow 采样、共享定位噪声、EM 责任权重和不确定性权重。对每张候选的同值像素副本求原 U 的像素梯度，再将它作为常量接回生成图。前向保留原 U 标量，外层训练损失施加一次调度权重 λ。普通定位主损失和生成主损失仍各自求导。[模型实现](unilip/model/language_model/unified_unilip.py) · [训练入口](train_csgo.py)

| 设置 | 取值 |
|---|---|
| Stage 2 | 严格加载 `exp39@12000` 模型权重，新建 optimizer、scheduler 和 RNG，续训 7550 步 |
| 目标 | `Lgen + 4 × Lloc + λ × U`，perception 关闭，λ 在 local 0～503 从 0 升至 1 |
| U2 | 两候选，candidate_tau=1，unc_tau=1，最小不确定性权重 0.05，时间权重 exp_sigma，系数 5 |
| 优化 | 源 batch 128，seed 42，AdamW，基础及 LoRA 峰值 LR 2e-5，action connector／norm／projector 峰值 LR 1e-4。warmup 252 步，余弦衰减至峰值的 0.1 |
| 保存与评测 | local 2000／4000／6000／7550 保存，可在自定义步数额外保存并恢复。6000 保存后继续训练。4000／7550 分别做 validation 定位和离散生成，以及 test 定位、离散和连续生成。推理 batch 为定位 32、生成 16 |

**实现验收。** 在已有 Seen-10 `exp40_1_s2_both@6000` 上保留该 checkpoint 的原始损失权重，固定同一条 `seen_train` 样本（index 337）与随机种子 17，分别执行两种反传模式。确定性 FP32 下两组的前向 U 均为 1.63275945×10⁻⁵，两候选的 EM 与不确定性权重一致。共享 LLM 上，新 U 梯度相对于标准模式独立测得的图像路径相对误差为 0，两项主损失各自的共享梯度相对误差也为 0。截断图像路径后测得的评价器直接梯度范数从 7.65674×10⁻⁴ 变为 0。两种模式下，273 个定位私有张量来自 U 的非零梯度数均为 0。真实 BF16 和 gradient checkpointing 下执行两个微批次的普通反向累积，全部已产生的梯度为有限值，336 个共享 LoRA 张量有非零梯度。[本机配对验收摘要](outputs_diagnostics/aux_loc_imageonly_acceptance_20261203/summary.json) · [CPU 回归](tests/test_aux_loc_image_only.py)

实际加载本组 YAML 与 `exp39@12000` 后，在单 GPU 的 DeepSpeed ZeRO-0、BF16 和 gradient checkpointing 下，将调度设在 local250（λ=0.497018），以 microbatch 1、GAS 128 连续执行两次 `engine.backward`。每次的 1152 个参数梯度及其 FP32 累积缓冲区均为有限值，`global_steps=0`。本检查覆盖反传与累积，多卡通信及完整训练按正式运行记录。64 项相关 CPU 测试通过，4000／7550 × validation／test 的 8 条推理和评测路径通过只读检查。[DeepSpeed 记录](outputs_diagnostics/aux_loc_imageonly_acceptance_20261203/deepspeed.json)

## 2026-11-13：设计与实验定位

首批四个独立实验是从原始模型开始的 `exp39_consloc2`，以及从同一 `exp39@12000` 模型开始的 `exp40_s2_P4`、`exp40_s2_U2`、`exp40_s2_both`。用户已确认 `consloc2` 指**主定位损失 `alpha_loc_loss=2`**，不是辅助定位损失；该 Stage 1 实验的全部辅助目标仍关闭。原三个 exp40 的主定位权重保持 **4**，不使用新 α2 实验作为来源。随后批准新增从`exp39@16000`开始的`exp40_1_s2_both`，其6000步、更高学习率的独立设置见[新增方案](#exp40-1-s2-both-20261113)。

首批四组正式终点均为累计 **19550次 optimizer 更新**，与 exp37／exp39 对齐；按既定比较口径，exp32_gen／loc 的19500与19550之间50步差异视为允许误差，表格保留各自实际步数。新增`exp40_1_s2_both`累计为**22000步**，单独标注为额外预算探索组。相同更新数不表示相同FLOPs或GPU时间。复用现有权重可减少本轮新增计算，但完整两阶段方法成本仍包括各自Stage 1前缀。

用户决定将新增训练预算优先投入 exp39 基座，本轮不安排 exp38 四分支继续至final。已有 exp38 的4000步结果和恢复能力保留，不删除checkpoint，也不将缺少final描述为已经证明最终失败。此前[exp38／exp39结果与对照](CSGO_BENCHMARK_V2_EXP38_SEEN10.md)仍用于报告已观察到的取舍。

## 配置矩阵

| 实验 | 权重初始化 | Stage 1主αloc | Stage 2主αloc | perception终值／attention | aux-loc终值／candidate_tau | 本实验训练长度 | 累计final |
|---|---|---:|---:|---|---|---:|---:|
| `exp39_consloc2` | 原始UniLIP-1B＋π0.5；不加载exp39 | 2 | — | 关闭 | 关闭 | Stage 1 19550 | 19550 |
| `exp40_s2_P4` | `exp39/checkpoint-12000/model.safetensors` | 4 | 4 | 0.05／false | 关闭 | Stage 2 7550 | 12000＋7550＝19550 |
| `exp40_s2_U2` | 同一exp39@12000 | 4 | 4 | 关闭 | 1／1 | Stage 2 7550 | 12000＋7550＝19550 |
| `exp40_s2_U2_imageonly` | 同一exp39@12000 | 4 | 4 | 关闭 | 1／1，仅经生成图像回传 | Stage 2 7550 | 12000＋7550＝19550 |
| [exp40_s2_U5](csgo_configs/exp40_s2_U5.yaml) | 同一exp39@12000 | 4 | 4 | 关闭 | 0.5／1 | Stage 2 7550 | 12000＋7550＝19550 |
| [exp40_s2_U4](csgo_configs/exp40_s2_U4.yaml) | 同一exp39@12000 | 4 | 4 | 关闭 | 1／0.001 | Stage 2 7550 | 12000＋7550＝19550 |
| [exp40_s2_U2_decay](csgo_configs/exp40_s2_U2_decay.yaml) | 标准 U2@local4000，完整恢复 | 4 | 4 | 关闭 | 1→0.5／1 | 复用前4000，新增3550 | 12000＋4000＋3550＝19550 |
| `exp40_s2_both` | 同一exp39@12000 | 4 | 4 | 0.05／false | 1／1 | Stage 2 7550 | 12000＋7550＝19550 |
| `exp40_1_s2_both` | `exp39/checkpoint-16000/model.safetensors` | 4 | 4 | 0.05／false | 1／1 | Stage 2 6000 | **16000＋6000＝22000** |

`P4`／`U2` 是3maps中辅助目标的配方来源，不是模型权重来源。P4使用当前定位头对应的teacher、vision-tower特征SmoothL1、teacher detach、无EMA、`loc_perception_use_attention_weight=false`、`linear_1m_sigma`时间权重。U2使用combined EM＋uncertainty、2候选、candidate_tau=1、unc_tau=1、unc_min_weight=0.05、共享定位噪声、`exp_sigma` λ=5、不额外renormalize。

## 训练、保存与评测节点

下表的 Stage 2 通用设置适用于直接从 exp39 初始化的实验。U5 沿用标准 U2 的保存、暂停和评测节点。2026-12-22 起，[U4 的 YAML](csgo_configs/exp40_s2_U4.yaml) 指定保存 1500／3000／4000／5500／7000／7550，只在 4000 和 7550 推理评测。U2_decay 继承 U2 的初始 4000 步、优化器、调度器和 RNG，具体差异见[分叉说明](#exp40-u2-next-20261219)。

| 设置 | exp39_consloc2 | exp40（exp39@12000来源） |
|---|---|---|
| 初始化方式 | 与exp39相同的原始初始化，独立训练 | 只加载exp39@12000模型权重，新建optimizer／scheduler／RNG，local step从0开始 |
| optimizer | AdamW；β=(0.9,0.999)、eps=1e-8、WD=0、clip norm=1 | 相同 |
| 普通参数／活动LoRA峰值LR | 1e-4 | 2e-5 |
| action connector／norm／projector峰值LR | 5e-4 | 1e-4 |
| scheduler | cosine_with_min_lr；继承exp39的min_lr=1e-5 | cosine_with_min_lr；min_lr_rate=0.1 |
| 学习率warmup | ratio=0.003，19550步对应59步 | **252步** |
| 辅助权重ramp | 无 | 启用的目标在local0～503线性升至矩阵终值，之后恒定 |
| 源样本有效batch／seed | 128／42 | 128／42 |
| 总调度长度 | 固定19550，epoch参数保持50 | 固定7550，epoch参数保持50；max_steps优先 |
| 完整checkpoint | 每4000步保存：4000、8000、12000、16000，另存final=19550；最多保留最近2份（2026-11-16更新） | P4／both 为4000、7550，保留2份。两组 U2 为2000、4000、6000、7550及自定义暂停点，保留全部（2026-12-10更新） |
| 根目录重复模型导出 | 关闭 | 关闭 |
| 默认训练行为 | 一次训练到final；可在4000／8000／12000／16000暂停 | 首次默认 P4／both 在4000暂停，两组 U2 在2000暂停。`--stop-after-step 0` 训练至7550 |
| validation／test评测节点 | 16000、final=19550；4000／8000／12000仅作中间保存，随新checkpoint滚动清理 | local4000、final=7550，分别对应累计16000／19550 |

两组 U2 的 `--stop-after-step` 支持 1～7550 内任意整数。命中指定步时保存完整恢复状态后退出。local 6000（累计 18000）是固定保存点，保存后继续训练，除非将暂停点设为 6000。validation 和 test 的推理评测节点为 local 4000 和 7550。使用更新后的入口恢复旧配方时，仍会在随后经过的固定保存点保存完整 checkpoint。训练结束后保留固定与自定义暂停点的 checkpoint。[标准 U2 命令](record.md#exp40-s2-u2-checkpoints) · [image-only 命令](record.md#exp40-s2-u2-imageonly)

`exp39_consloc2`正常保存final后仅保留16000和19550两个完整checkpoint；12000不再长期保留。正在运行的进程不会热更新保存策略，需在使用新入口启动或恢复时生效；已错过的保存节点不会补回。

旧的三节点／keep3运行记录仍可评测；训练入口在严格核对配置与运行参数后，仅迁移保存策略，完整恢复optimizer／scheduler／RNG及19550步调度。dry run不改写运行记录。2026-11-16保存策略变更已通过54项CPU测试，其中小模型实测五次保存与暂停恢复后只保留最后两个完整checkpoint；本次未执行项目实验或清理既有权重。

Stage 2缩放沿用既有两阶段关系：以6000步版本的warmup200、ramp400为基准，分别取 `round(200×7550/6000)=252` 与 `round(400×7550/6000)=503`。不能将ramp误写为2×252。在4000暂停时，scheduler仍按7550步计算；之后完整恢复本实验optimizer／scheduler／RNG，继续剩余3550步，不重新warmup，不重复加载Stage 1权重。

已有来源已做只读身份核查：exp39@12000的Trainer为12000/19550，模型大小4,577,302,678字节；保存配方为主α4、全部辅助关闭。首次实际训练前，入口继续检查来源的实验身份、配方、checkpoint step、结构及SHA-256，并要求三个分支绑定同一来源。首次初始化不要求exp39完成final；本实验恢复必须使用自己的完整checkpoint，不能跨P4／U2／both恢复。

## 数据与推理口径

使用现有完整Seen-10：50000条训练、5000条validation、20000条离散test、12800帧连续test。地图、数据划分和benchmark指标保持不变。

- validation的`--task all`只包含定位和离散生成；test的`--task all`包含定位、离散生成和连续生成。连续生成仅接受test。
- 新实验固定默认定位推理batch32、生成batch16，seed42；metrics使用相同batch参数定位对应产物，生成指标计算batch仍为1。支持单独选择`localization`、`gen`、`gen_continuous`。
- 每个实验／checkpoint／split／seed／batch独立保存推理配置、manifest与结果，按十图等权宏平均汇总。生成沿用现有推理模型模式；与已有结果比较时保持相同batch及推理设置，不将batch差异归因于辅助目标。
- 16000／4000是中间报告节点，final为固定完整终点。新的超参选择使用现有validation；test完整报告指定节点，不拼接各checkpoint最优指标。既有test结果参与了本轮探索方向的提出，论文中不将它描述为完全未观察的调参过程。
- 配置默认minimal资产。首次train将`--asset-mode minimal`替换为`--asset-mode full --data-dir /path/to/preprocessed_data`即可切换全量资产；这只改变资产读取路径，不改变样本集合。resume／infer／metrics继承已保存的资产配置，不中途切换后端。

## 实现范围与验收要求

1. `scripts/run_exp37_seen10.py`注册`exp39_consloc2`，保持原exp37／exp39／exp37_s2行为；新配置相对exp39改变实验身份与主αloc，2026-11-16再将本组保存节点扩为每4000步加final、最多保留最近2份，训练目标和学习率调度不变。
2. 新增独立`scripts/run_exp40_seen10.py`和三份同名YAML，提供validate／train／infer／metrics及自身恢复；保留旧exp38入口和历史实验身份。
3. 新入口仅在显式`--execute`时写运行快照或启动子进程；只读validate／dry run不启动训练、推理、评测。
4. CPU验证覆盖来源身份、主／辅助目标路由、7550调度、252／503缩放、精确保存、完整恢复、评测节点、batch／split路由及minimal／full切换。真实来源检查不加载大模型到GPU。
5. 可执行命令集中在[record.md新增章节](record.md#exp39-exp40-seen10-20261113)，三个exp40均将4000阶段和恢复final分开，是否继续由用户决定。

## 实验进度与结果记录

2026-12-19 更新两组 U2 和同预算 both 的本机同步状态。已登记结果均为 Seen-10 十图等权宏平均，seed42，定位推理 batch32、生成推理 batch16。test 定位和离散各20000条，连续12800帧，validation 定位和离散各5000条。

| 实验 | 训练状态 | 保存节点 | validation节点 | test节点 | 结果 |
|---|---|---|---|---|---|
| `exp39`（主 αloc=4） | 19550/19550，epoch50 | 本机有12000／16000／19550权重和状态 | 本机未见摘要 | 16000／19550三项均已同步 | [累计16000步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)／[final test](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112) |
| `exp39_consloc2` | 19550/19550，epoch50 | 本机有16000／19550权重和状态，keep2 | 两节点定位／离散均已同步 | 两节点三项均已同步 | [十份实测摘要](#exp39-consloc2-results-20261119) |
| `exp39_consloc12` | 19550/19550，epoch50 | 本机有16000／19550权重和状态 | 本机未见摘要 | 16000／19550三项均已同步 | [累计16000步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)／[final test](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112) |
| `exp40_s2_P4` | local7550/7550，累计19550 | 本机有local4000／7550权重和状态 | 本机未见摘要 | 两节点三项均已同步 | [累计16000步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)／[final test](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112) |
| `exp40_s2_U2` | [local7550/7550](outputs/csgo_1b/exp40_s2_U2/checkpoint-7550/trainer_state.json)，累计19550 | 本机有local4000／7550权重和状态 | 4000／7550本机未见摘要 | 两节点三项均已同步 | [标准 U2](#exp40-u2-results-20261219) |
| `exp40_s2_U2_imageonly` | [local7550/7550](outputs/csgo_1b/exp40_s2_U2_imageonly/checkpoint-7550/trainer_state.json)，累计19550 | 本机有local4000／7550权重和状态 | 4000／7550本机未见摘要 | 两节点三项均已同步 | [仅经生成图像回传](#exp40-u2-results-20261219) |
| `exp40_s2_U5` | 未启动 | 计划2000／4000／6000／7550 | 计划4000／7550 | 计划4000／7550 | [命令](record.md#exp40-s2-u5) |
| `exp40_s2_U4` | 未启动 | 计划1500／3000／4000／5500／7000／7550 | 计划4000／7550 | 计划4000／7550 | [命令](record.md#exp40-s2-u4) |
| `exp40_s2_U2_decay` | 未启动，父状态已核对 | 继承4000，计划新增6000／7550 | 4000沿用父组（本机未见），计划7550 | 4000引用父组，计划7550 | [命令](record.md#exp40-s2-u2-decay) |
| `exp40_s2_both` | 评测绑定local4000／7550，累计16000／19550 | 本机未见权重和 Trainer 状态 | 本机未见摘要 | 两节点三项均已同步 | [累计16000步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)／[final test](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112) |
| `exp40_1_s2_both` | local6000/6000，累计22000 | 本机有local2000／4000／6000权重和状态 | local2000定位／离散均已同步，4000／6000未见摘要 | 三节点三项均已同步 | [18000／20000／22000步](#exp40-1-s2-both-results-20261201) |

已按 checkpoint、split、seed、推理 batch、评测样本数及十图逐图指标复核，每份已登记生成摘要的评测覆盖率为100%。两组 U2 的训练计划均记录从本组 local6000 恢复，本机仅见 local4000／7550 两个 checkpoint 目录。local2000／6000 仅用于保存和恢复。P4 与额外预算 both 组的训练计划绑定不同的 Stage 1 checkpoint，均使用两卡×micro4×GAS16。[P4 训练计划](outputs/csgo_1b/exp40_s2_P4/experiment_plan.json)、[额外预算 both 训练计划](outputs/csgo_1b/exp40_1_s2_both/experiment_plan.json)

<a id="exp39-exp40-test-overview"></a>

### Seen-10 test 结果简表

指标为十图等权宏平均，定位／生成推理 batch 为 32／16，seed 为 42。`exp40_1_s2_both` 从 `exp39@16000` 续训，local4000 和 local6000 分别对应累计 **20000** 和 **22000** 步。表中的“—”表示该项评测摘要待同步。

| 实验 | Checkpoint step | 累计步数 | XY↓ | Z↓ | Pitch↓ | Yaw↓ | 离散 PSNR↑ | 离散 LPIPS↓ | 离散 FID↓ | 连续 FVD↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp39` | 16000 | 16000 | 49.459 | 3.072 | 2.883 | 26.914 | 13.708 | 0.626 | 35.956 | 959.891 |
| `exp39_consloc2` | 16000 | 16000 | 116.252 | 5.831 | 3.416 | 49.567 | 14.066 | 0.611 | 36.283 | 888.619 |
| `exp39_consloc12` | 16000 | 16000 | 102.510 | 5.451 | 3.074 | 43.329 | 13.799 | 0.621 | 35.719 | 915.466 |
| `exp40_s2_P4` | local4000 | 16000 | 48.188 | 3.093 | 3.149 | 26.848 | 13.710 | 0.626 | 36.319 | 933.683 |
| `exp40_s2_U2` | local4000 | 16000 | 48.034 | 3.087 | 2.812 | 27.146 | 13.707 | 0.624 | 36.174 | 960.649 |
| `exp40_s2_U2_imageonly` | local4000 | 16000 | 50.753 | 3.047 | 2.716 | 26.515 | 13.647 | 0.627 | 36.456 | 945.199 |
| `exp40_s2_both` | local4000 | 16000 | 50.861 | 3.072 | 3.111 | 26.913 | 13.691 | 0.625 | 36.308 | 959.078 |
| `exp40_1_s2_both` | local2000 | 18000 | 49.388 | 3.368 | 3.028 | 26.865 | 13.593 | 0.624 | 37.657 | 963.824 |
| `exp39` | 19550 | 19550 | 47.050 | 2.863 | 2.713 | 26.119 | 13.839 | 0.621 | 35.400 | 921.205 |
| `exp39_consloc2` | 19550 | 19550 | 105.651 | 5.415 | 3.096 | 46.347 | 14.189 | 0.604 | 35.227 | 865.734 |
| `exp39_consloc12` | 19550 | 19550 | 95.145 | 5.157 | 3.132 | 41.284 | 13.926 | 0.614 | 35.530 | 879.816 |
| `exp40_s2_P4` | local7550 | 19550 | 46.769 | 2.876 | 2.736 | 26.079 | 13.745 | 0.623 | 35.659 | 921.985 |
| `exp40_s2_U2` | local7550 | 19550 | 46.334 | 2.871 | 2.743 | 26.008 | 13.743 | 0.623 | 35.700 | 922.893 |
| `exp40_s2_U2_imageonly` | local7550 | 19550 | 46.317 | 2.878 | 2.816 | 26.169 | 13.708 | 0.623 | 36.505 | 918.193 |
| `exp40_s2_both` | local7550 | 19550 | 46.290 | 2.853 | 2.774 | 26.258 | 13.732 | 0.623 | 36.196 | 940.793 |
| `exp40_1_s2_both` | local4000 | 20000 | 47.051 | 3.015 | 2.630 | 26.182 | 13.839 | 0.618 | 35.686 | 917.087 |
| `exp40_1_s2_both` | local6000 | 22000 | 44.603 | 2.806 | 2.818 | 25.153 | 13.868 | 0.617 | 35.611 | 914.048 |

完整指标与源 JSON 见各节点明细。累计 16000 步表包含相同步数和推理批量的单任务结果，最终对照表也记录了单任务路线的 19500 与 25500 步结果及推理批量。[16000 步明细](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)、[final 明细](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)、[exp40_1_s2_both 三节点明细](#exp40-1-s2-both-results-20261201)

### 实现验收（2026-11-13）

- 新增[exp39_consloc2配置](csgo_configs/exp39_consloc2.yaml)及exp37入口注册；三组Stage 2配置分别为[P4](csgo_configs/exp40_s2_P4.yaml)、[U2](csgo_configs/exp40_s2_U2.yaml)、[both](csgo_configs/exp40_s2_both.yaml)，由[独立exp40入口](scripts/run_exp40_seen10.py)管理。旧exp38入口未修改。
- exp37／exp39入口、旧exp38入口、新exp40入口和精确保存／暂停恢复组件共**75项CPU测试通过**。覆盖错误来源拒绝、主／辅助配方、固定horizon、自身完整恢复、评测节点、validation／test路由、推理batch与产物身份。保存组件使用临时目录中的合成小模型验证，不是本项目实验训练。
- record新增9个bash片段及其中7个nohup主体均通过`bash -n`；42次CLI参数解析通过。原record内容及CRLF换行保持不变。新实验的4000与final阶段为独立手动片段。
- 真实exp39@12000仅做CPU只读预检：模型SHA-256为`d1cb5c67aa0cc2103fca517c8ebdd622bc70db0ce96a8582fd0d7c55d6c3317f`，2830个张量、1128个LoRA张量，Trainer为12000/19550；未将大模型载入GPU。首次实际执行仍由入口重新检查并绑定来源。
- 未启动任何新实验的训练、推理或指标计算；训练／结果目录不由文档和dry run创建。GPU可运行性和实际指标需由用户在远端执行后确认。

## 对资源转向的判断（2026-11-13设计阶段）

将后续预算转向exp39基座是合理的搜索决策。当前同累计16000步，exp39的离散五项指标均优于exp38各分支，且多数定位／连续指标更好；α4是值得继续检验的Stage 1设置。此前优先完成exp38 final的建议，主要服务于完成原路线的固定终点对照；当前可以优先追求新基座上的完整方案效果。

但“exp38完全落后”不符合全部指标：exp38 joint α8／4／12的Z分别为2.974／3.030／3.016，优于exp39的3.072；Stage 2 α12的Pitch为2.667、FVD为937.934，也优于exp39的2.883／959.891。应表述为“exp39整体更有吸引力，因此不再优先追加exp38计算”，而非“已证明exp38 final无价值”。这些是已观察到的4000／16000节点取舍，不是对未运行final的结论。

原三组exp40可比较辅助配方，并判断其完整两阶段路线相对exp39单阶段、exp37与单任务模型的最终表现；`both`对`P4`／`U2`还能衡量加入另一项辅助的条件增量。但exp40与单阶段exp39之间同时改变了学习率路径和optimizer重置，不能将全部差异写成辅助loss净收益。若最终需要严格证明“辅助＋联合优于同基座无辅助联合续训”，后续应补同来源、同α4、同Stage 2调度的无辅助续训对照。新增`exp40_1_s2_both`同样开启辅助；本次仍未创建无辅助Stage 2对照。

<a id="exp40-1-s2-both-20261113"></a>

## 2026-11-13：exp40_1_s2_both，从exp39@16000继续6000步

本方案已经用户审核通过。新增[配置](csgo_configs/exp40_1_s2_both.yaml)，仍由[exp40入口](scripts/run_exp40_seen10.py)管理，使用独立实验目录。已有三组的12000来源、7550步调度、学习率、保存节点及恢复身份不变。完整串行和中断恢复命令见[record.md](record.md#exp40-1-s2-both-20261113)。

### 来源、目标与超参

只加载`outputs/csgo_1b/exp39/checkpoint-16000/model.safetensors`。它来自原19550步Stage 1调度的第16000步，不另训一个总长度16000的Stage 1。首次Stage 2新建AdamW、scheduler、RNG及local step；后续仅恢复本组完整状态。主目标为`L_gen＋4×L_loc`，辅助为P4＋U2：perception终值0.05、attention=false，aux-loc终值1、combined、2候选、candidate_tau=1；其他辅助细节、LoRA及冻结范围继承原both。

| 项目 | exp40_s2_both（原方案） | exp40_1_s2_both（新增） |
|---|---|---|
| Stage 1来源 | exp39@12000 | **exp39@16000** |
| Stage 2／累计final | 7550／19550 | **6000／22000** |
| 普通参数／活动LoRA峰值LR | 2e-5 | **3e-5** |
| action connector／norm／projector峰值LR | 1e-4 | **1.5e-4** |
| 学习率warmup | 252步 | **200步** |
| 辅助权重ramp | 0～503 | **0～400**，两项分别从0升至0.05／1 |
| scheduler | cosine_with_min_lr，min_lr_rate=0.1 | 相同；两类最终LR为3e-6／1.5e-5 |
| optimizer | AdamW，β=(0.9,0.999)，eps=1e-8，WD=0，clip norm=1 | 相同 |
| 有效基础batch／seed | 128／42 | 相同 |
| 完整checkpoint／保留数量 | 4000、7550／2 | **2000、4000、6000／3** |
| 默认首次暂停 | local4000 | **local2000**；`--stop-after-step 0`可完整训练6000 |
| 根目录重复模型导出 | 关闭 | 关闭 |

新学习率是原Stage 2的1.5倍，保持5倍组间比例；200／400分别恢复6000步版本的约3.33% warmup和6.67%辅助ramp。exp39@16000的日志学习率约1.72e-5，本组通过warmup重新升至3e-5；这是已批准的探索取值，尚未证明优于旧配方。

### 节点与执行行为

| local step | 累计step | 保存 | validation | test |
|---:|---:|---|---|---|
| 2000 | 18000 | 完整模型及optimizer／scheduler／RNG／Trainer | 定位＋离散生成 | 定位＋离散＋连续生成 |
| 4000 | 20000 | 同上 | 同上 | 同上 |
| 6000／final | 22000 | 同上 | 同上 | 同上 |

提供一段手动启动的串行命令：训练到2000并评测，再完整恢复到4000并评测，最后恢复到6000并评测。中间暂停不压缩6000步scheduler，不重新warmup、不再次加载Stage 1权重。失败时由`set -euo pipefail`停止该段队列，用户从最后保存的本实验checkpoint恢复；训练已到6000时只补缺失评测。

默认定位推理batch32、生成batch16、seed42，指标计算batch1；minimal／full切换沿用前文。所有节点使用独立checkpoint／split／seed／batch目录；validation的all不包含连续生成，test的all包含三项。`final`在本实验中为6000，原三个exp40仍为7550。

### 对照与工程约束

- 完整路径比19550多2450更新（12.53%），比19500多2500更新（12.82%）。该差异不属于既定50步容差；表格明确写累计22000，不能称作与19500／19550等更新预算。已有16000权重可复用，本轮实际新增训练为6000步；完整方法仍计入前缀成本。
- 相对原both同时改变来源节点、学习率、Stage 2长度和累计预算，结果评价整体训练路线；不能单独归因于辅助或更高LR。若后续需要严格辅助归因，需另设同16000来源、同6000调度的无辅助对照，本次未新增。
- 入口按实验管理来源、horizon、LR、warmup、ramp和checkpoint列表。来源hash只在使用同一Stage 1 checkpoint的分支间要求一致：原三组绑定exp39@12000，新组独立绑定exp39@16000；两组来源可以共存，不能跨来源或跨实验resume。
- 入口在手动传入`--execute`时执行训练、推理或评测。已同步的训练和评测状态见[2000步结果](#exp40-1-s2-both-test-2000-20261119)。

### 新增实验实现验收（2026-11-13）

- exp37／exp39入口、exp40入口和保存／暂停恢复组件共**64项CPU测试通过**，其中exp40为14项；验证固定6000调度、完整恢复、来源分组、评测节点和batch产物身份。组件测试仅使用临时目录中的合成小模型。
- 对修改前保存的原三组exp40共12种训练计划逐项比对，配置、命令、runtime和fingerprint全部一致，覆盖默认、完整训练、full资产和双卡设置。
- 真实exp39@16000只读预检通过：Trainer为16000/19550，2830个张量、1128个LoRA张量，SHA-256为`37060de430c54a201ca304bdd20992595de2d4b58eadd07c3c3060cbd1fdc5a3`。首次实际执行仍重新校验并绑定来源；本次未载入GPU。
- record新增4个bash片段及2个nohup主体均通过语法检查；以占位函数模拟首次与三个恢复节点，确认2000→4000→6000顺序、恢复标志、各split与batch参数。未执行真实实验命令，原record字节和CRLF保持不变。
- 扩展至旧exp38的83项测试时，旧exp38两个测试方法中的3个子用例报错：其`JOINT_EXPERIMENTS`已包含`exp38_s2_both`，使both误入“禁止辅助loss”检查。已核对旧入口及测试与当前HEAD一致，本次未修改；该问题不影响独立exp40入口，但不能将扩展测试记为全部通过。
- 新实验的训练、定位和生成结果目录均未创建；GPU端训练／推理／评测尚未执行。

<a id="exp39-consloc2-results-20261119"></a>

## 2026-11-19：exp39_consloc2 实测结果

训练状态为19550/19550、epoch50，本机保留16000和19550两个完整模型。它从原始 UniLIP＋π0.5 初始化，主定位权重为2，所有辅助目标关闭。与 `exp39` 的保存配方相比，训练目标只改变主定位权重，另外有实验名和保存节点／轮换设置差异。实际训练均为两卡×micro64×GAS1，有效基础 batch128、seed42。训练来源见[本组计划](outputs/csgo_1b/exp39_consloc2/experiment_plan.json)及[最终 Trainer 状态](outputs/csgo_1b/exp39_consloc2/checkpoint-19550/trainer_state.json)。

以下均为 Seen-10 十图等权宏平均。已核对十份摘要的 checkpoint、split、seed、batch、样本数及逐图指标，重算宏平均与摘要一致。定位推理 batch32、10步，生成 batch16、20步，均使用 minimal 资产。生成指标为 CUDA 上的 `benchmark_v2_core`，计算 batch1、paired_size448，连续 FVD 使用 clip length16、stride16、size224。

### 定位

| Split | Checkpoint | 样本数 | 推理 batch | XY↓ | Z↓ | Pitch↓ | Yaw↓ | 摘要 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| validation | 16000 | 5000 | 32 | 105.445 | 5.548 | 3.530 | 44.022 | [JSON](outputs_loc/benchmark_v2/exp39_consloc2/checkpoint-16000/validation/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |
| validation | 19550 | 5000 | 32 | 94.558 | 5.115 | 3.191 | 40.600 | [JSON](outputs_loc/benchmark_v2/exp39_consloc2/checkpoint-19550/validation/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |
| test | 16000 | 20000 | 32 | 116.252 | 5.831 | 3.416 | 49.567 | [JSON](outputs_loc/benchmark_v2/exp39_consloc2/checkpoint-16000/test/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |
| test | 19550 | 20000 | 32 | 105.651 | 5.415 | 3.096 | 46.347 | [JSON](outputs_loc/benchmark_v2/exp39_consloc2/checkpoint-19550/test/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |

### 离散生成

| Split | Checkpoint | 样本数 | 推理 batch | PSNR↑ | SSIM↑ | LPIPS↓ | Boundary_F1↑ | FID↓ | 摘要 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| validation | 16000 | 5000 | 16 | 14.407 | 0.431 | 0.597 | 0.523 | 62.774 | [JSON](outputs_eval/benchmark_v2/exp39_consloc2/checkpoint-16000/validation/seed_42/infer_bs16/discrete/summary.json) |
| validation | 19550 | 5000 | 16 | 14.570 | 0.430 | 0.589 | 0.530 | 62.436 | [JSON](outputs_eval/benchmark_v2/exp39_consloc2/checkpoint-19550/validation/seed_42/infer_bs16/discrete/summary.json) |
| test | 16000 | 20000 | 16 | 14.066 | 0.417 | 0.611 | 0.516 | 36.283 | [JSON](outputs_eval/benchmark_v2/exp39_consloc2/checkpoint-16000/test/seed_42/infer_bs16/discrete/summary.json) |
| test | 19550 | 20000 | 16 | 14.189 | 0.416 | 0.604 | 0.521 | 35.227 | [JSON](outputs_eval/benchmark_v2/exp39_consloc2/checkpoint-19550/test/seed_42/infer_bs16/discrete/summary.json) |

### 连续生成 test

| Checkpoint | 帧数 | 推理 batch | PSNR↑ | SSIM↑ | LPIPS↓ | Boundary_F1↑ | TWE↓ | TDE↓ | OFE↓ | FVD↓ | 摘要 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16000 | 12800 | 16 | 14.420 | 0.422 | 0.593 | 0.530 | 34.471 | 40.709 | 17.222 | 888.619 | [JSON](outputs_eval/benchmark_v2/exp39_consloc2/checkpoint-16000/test/seed_42/infer_bs16/continuous/summary.json) |
| 19550 | 12800 | 16 | 14.569 | 0.420 | 0.586 | 0.535 | 34.002 | 40.264 | 17.252 | 865.734 | [JSON](outputs_eval/benchmark_v2/exp39_consloc2/checkpoint-19550/test/seed_42/infer_bs16/continuous/summary.json) |

两节点六项生成评测的60份逐图 JSON 均记录匹配率100%，缺失和额外预测均为0。预测图片同步期间曾只见部分文件，本节覆盖数取自完整的评测 JSON。两节点 test 数值见[16000步对照](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)和[final test对照](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)。

<a id="exp40-1-s2-both-test-2000-20261119"></a>

<a id="exp40-1-s2-both-results-20261201"></a>

## 2026-12-01：exp40_1_s2_both 同步结果

Stage 2 从 `exp39@16000` 加载模型，主 αloc=4，启用 P4＋U2，实际两卡×micro4×GAS16，有效基础 batch128。本机已同步 local2000／4000／6000 的模型和 Trainer 状态，最终训练步数为 6000/6000。累计步数为 18000／20000／22000，本节单列该训练预算。[训练计划](outputs/csgo_1b/exp40_1_s2_both/experiment_plan.json)、[最终 Trainer 状态](outputs/csgo_1b/exp40_1_s2_both/checkpoint-6000/trainer_state.json)

### Test 定位

| Stage 2 checkpoint | 累计步数 | XY↓ | Z↓ | Pitch↓ | Yaw↓ | 摘要 |
|---|---:|---:|---:|---:|---:|---|
| 2000 | 18000 | 49.388 | 3.368 | 3.028 | 26.865 | [JSON](outputs_loc/benchmark_v2/exp40_1_s2_both/checkpoint-2000/test/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |
| 4000 | 20000 | 47.051 | 3.015 | 2.630 | 26.182 | [JSON](outputs_loc/benchmark_v2/exp40_1_s2_both/checkpoint-4000/test/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |
| 6000（final） | 22000 | 44.603 | 2.806 | 2.818 | 25.153 | [JSON](outputs_loc/benchmark_v2/exp40_1_s2_both/checkpoint-6000/test/seed_42/infer_bs32/benchmark_csgo_v2_loc.json) |

### Test 离散生成

| Stage 2 checkpoint | 累计步数 | PSNR↑ | SSIM↑ | LPIPS↓ | Boundary_F1↑ | FID↓ | 摘要 |
|---|---:|---:|---:|---:|---:|---:|---|
| 2000 | 18000 | 13.593 | 0.404 | 0.624 | 0.510 | 37.657 | [JSON](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-2000/test/seed_42/infer_bs16/discrete/summary.json) |
| 4000 | 20000 | 13.839 | 0.411 | 0.618 | 0.514 | 35.686 | [JSON](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-4000/test/seed_42/infer_bs16/discrete/summary.json) |
| 6000（final） | 22000 | 13.868 | 0.410 | 0.617 | 0.515 | 35.611 | [JSON](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-6000/test/seed_42/infer_bs16/discrete/summary.json) |

### Test 连续生成

| Stage 2 checkpoint | 累计步数 | PSNR↑ | SSIM↑ | LPIPS↓ | Boundary_F1↑ | TWE↓ | TDE↓ | OFE↓ | FVD↓ | 摘要 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2000 | 18000 | 13.867 | 0.407 | 0.611 | 0.521 | 37.455 | 43.531 | 17.496 | 963.824 | [JSON](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-2000/test/seed_42/infer_bs16/continuous/summary.json) |
| 4000 | 20000 | 14.184 | 0.414 | 0.601 | 0.526 | 36.285 | 42.406 | 17.281 | 917.087 | [JSON](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-4000/test/seed_42/infer_bs16/continuous/summary.json) |
| 6000（final） | 22000 | 14.187 | 0.413 | 0.601 | 0.526 | 36.551 | 42.631 | 17.365 | 914.048 | [JSON](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-6000/test/seed_42/infer_bs16/continuous/summary.json) |

### Validation（local2000，累计18000）

| XY↓ | Z↓ | Pitch↓ | Yaw↓ | PSNR↑ | SSIM↑ | LPIPS↓ | Boundary_F1↑ | FID↓ | 摘要 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 41.634 | 3.092 | 2.970 | 21.901 | 13.865 | 0.415 | 0.612 | 0.515 | 64.731 | [定位](outputs_loc/benchmark_v2/exp40_1_s2_both/checkpoint-2000/validation/seed_42/infer_bs32/benchmark_csgo_v2_loc.json)／[离散生成](outputs_eval/benchmark_v2/exp40_1_s2_both/checkpoint-2000/validation/seed_42/infer_bs16/discrete/summary.json) |

<a id="exp38-exp39-exp40-analysis-20261119"></a>

## 2026-11-19：exp38／exp39／exp40 分析（历史快照）

12月1日新增同步结果见[当前分析](#exp39-exp40-analysis-20261201)。

**exp39 的 αloc=4 仍是当前最均衡的无辅助联合基座。** 同为累计16000步、定位／生成 batch32／16 时，α4 的四项定位宏平均均优于 α2、α8（`exp37`）和 α12。相对 α8，α4 还改善了离散五项和连续六项。α2 的 XY 为116.252，α4 为49.459，误差增加135.05%。Z 和 Yaw 分别增加89.79%和84.17%，三项在十图均变差。到19550步，α2 的 validation XY 从105.445降至94.558，test XY 从116.252降至105.651，四个定位误差在两个 split 上均继续下降。同期 α4 的 test XY 已为47.050，α2 仍高124.55%。α12 的 final XY 为95.145，同样远高于 α4。α8 的 final 为历史 batch1，四种权重共同比较以16000步为准。

**αloc=2 在两个节点都以定位性能换来了更好的生成表现。** 同16000步相对 α4，离散4/5项改善，FID 从35.956升至36.283。连续八项均改善，FVD 从959.891降至888.619（−7.43%，十图均改善）。相对同节点生成单任务 `exp32_gen`，α2 在离散4/5、连续7/8项占优，FID、FVD 偏高，其中 FVD 为888.619比867.691。到19550步，在 batch32／16的 α2／4／12 三组对照中，α2 拿到13项生成指标中的12项最优，OFE 由 α4 最优。α2 的离散 PSNR／FID 为14.189／35.227，连续 FVD 为865.734，低于 α4 的921.205（十图均下降，宏平均−6.02%）和 α12 的879.816。自身从16000到final的 test 生成有10/13项改善，validation 离散有4/5项改善。α2／α12 保留为权重消融，联合基座优先 α4。源数值见[累计16000步对照](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)及[final对照](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)。

同16000步的单任务对照中，α4 联合模型的 XY、Pitch 优于 `exp32_loc`，Z、Yaw 略高。其离散 SSIM、FID 优于 `exp32_gen`，连续八项则均较差。当前实测给出了定位与生成之间的取舍，距离联合模型同时追平两个单任务仍有差距。详见[同累计步数三任务表](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)。

**exp38 的低学习率续训在累计16000步呈现局部收益。** 三个无辅助分支从同一 `exp37@12000` 续训。local4000 时，α4 相对 α8 改善 XY、Pitch、Yaw 和 FVD，Z 从2.974升至3.030。α12 相对 α8 改善 XY（52.309→50.624）、Pitch（3.236→2.667）和 FVD（973.564→937.934），Z 和 Yaw 走高。Stage 1 全程 α12 的大幅定位退化在这条晚期调权路线的观察点没有复现。保持 α8 的续训与单阶段 `exp37@16000` 相比，XY、Z、Yaw 改善，连续八项较差。单阶段 α4 的离散五项均优于同 batch 的三个 exp38 无辅助分支，XY 和 Yaw 也较低，这三个分支的 Z 更低。`exp38_s2_both` 对应的 FVD 为965.626，对照 joint 为973.564，同时 XY 从52.309升至54.076。两组推理 batch 分别为16／8和32／16，生成清单记录了活跃 Dropout，辅助损失的独立效应仍需同 batch 比较。四组 final 摘要尚缺，当前结论限于 local4000。详见[同累计步数三任务表](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)。

**exp40_1_s2_both 的已测2000步暂未表现出跨任务的净改善。** 对其实际起点 `exp39@16000`，XY（49.459→49.388）与 Yaw（26.914→26.865）变化很小，Z 从3.072升至3.368（+9.63%，十图均变差），Pitch 从2.883升至3.028。离散和连续的 LPIPS 及边界 F1 略有改善，离散 FID 从35.956升至37.657，连续 FVD 从959.891升至963.824。已经完成的 `exp39@19550` 在这17项指标均更好，但二者预算相差1550步。此对照反映从 α4 基座继续训练2000步后的整体变化，涉及重新设置学习率、重建优化器及新增辅助目标。同源、同调度的无辅助 Stage 2 对照仍是判断 P4＋U2 增量所需的证据。原三组 `exp40_s2_P4`、`exp40_s2_U2`、`exp40_s2_both` 暂无本机结果摘要，三种辅助配置当前无法排序。

后续先同步 `exp40_1_s2_both` 的 local2000 validation，已有续训按既定4000／6000节点观察，报告累计20000／22000步。若重点是论文的约19550步对照，优先做从 `exp39@12000` 起步的 `exp40_s2_both` 与同源同调度的无辅助联合续训，按local4000／7550成对评测。后续超参筛选依据 validation，test 按预定节点汇报。

<a id="exp39-exp40-analysis-20261201"></a>

## 2026-12-01：exp39／exp40 结果分析（历史快照）

本节保留当时的同步范围。标准 U2、image-only U2 和同预算 both 的完整 test 见[12月19日更新](#exp40-u2-results-20261219)。

- **exp39 的主定位权重 αloc=4 仍最均衡。** 在19550步的 Stage 1 三组同口径对照中，αloc=4 的四项定位误差最低。αloc=2 的 FVD 从921.205降至865.734，XY 误差从47.050升至105.651。αloc=12 的 FVD 为879.816，XY 误差为95.145。[Stage 1 final test](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)
- **P4 的中间节点收益在终点缩小。** 同为累计16000步，P4 相对单阶段 exp39 的 XY 误差从49.459降至48.188，FVD 从959.891降至933.683，Pitch 误差从2.883升至3.149。到累计19550步，XY 仍略低（46.769 对47.050），离散和连续生成的13项指标均略逊于 exp39，FVD 为921.985 对921.205。这组对照反映完整训练路线的差异，辅助损失的独立效果需与同源同调度的无辅助 Stage 2 匹配。[累计16000步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)、[final test](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)
- **同预算 both 的定位表现随续训改善。** 从 `exp39@12000` 起步的两组在累计16000步使用相同的推理口径。both 的 XY 和 FVD 分别为50.861和959.078，P4 为48.188和933.683。累计19550步时，both 的 XY 低于 P4 与 exp39（46.290 对46.769／47.050），Pitch 和 Yaw 则较高。该组 final 生成摘要和独立 U2 的结果仍待同步，当前证据只覆盖上述节点和任务。[同预算 test 对照](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)
- **从 exp39@16000 起步的 both 在累计22000步达到 XY 44.603、FVD 914.048。** 相较本组累计20000步，XY 从47.051下降，FVD 从917.087下降，Pitch 误差和三项时序误差上升。与 `exp39@19550` 相比，XY、Yaw、FVD 较低，离散 FID 较高（35.611 对35.400）。这一路线多2450次更新，并使用独立的 Stage 2 学习率设置。[额外预算 both 结果](#exp40-1-s2-both-results-20261201)

<a id="exp40-u2-results-20261219"></a>

## 2026-12-19：标准 U2 与 image-only U2 的 Seen-10 结果

**保留标准 U2 作为下一轮辅助训练的起点。** 在累计 19550 步，去掉评价器直接梯度后，XY 几乎持平，FVD 有所改善，但两个角度误差、离散 FID 和三项时序误差都增大。若以生成质量为主，单阶段 `exp39@19550` 仍是更强的同预算对照。

[标准 U2 训练计划](outputs/csgo_1b/exp40_s2_U2/experiment_plan.json)和[image-only 训练计划](outputs/csgo_1b/exp40_s2_U2_imageonly/experiment_plan.json)记录的 `exp39@12000` 权重 SHA-256 相同。两组均为 2 卡 × micro4 × GAS16，源 batch128，αloc=4，perception 关闭，aux-loc 在 local0～503 从 0 升至 1。实际配置除实验名和 `aux_loc_gradient_mode` 外一致，最终模型配置分别为 `legacy` 和 `image_only`。后者只截断 U 经定位评价器直接回到共享参数的分支，保留经生成图像的分支。两组评测都关闭辅助损失。

已复核两组、两节点共 12 份 test 摘要。每个节点的定位结果有 20000 个唯一的地图／帧组合，离散与连续生成分别匹配每图 2000 张和 20×64 帧，逐图评测均无缺失或额外预测。各任务的资产、样本顺序和噪声策略与同节点 `exp39`、P4、both 一致。定位推理 batch32、10 步，生成 batch16、20 步，生成指标 batch1。下表差值与逐图胜负按未舍入值计算，完整 17 项指标及源 JSON 见[累计16000步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-test-16000)和[累计19550步](CSGO_BENCHMARK_V2_EXP38_SEEN10.md#exp38-exp39-final-20261112)。

### 仅改变 U 的反传路径

Δ = image-only − 标准 U2。下列指标均为越低越好，负值表示 image-only 更好。末行给出 final 时 image-only 误差更低的地图数。

| Stage 2 节点 | XY↓ | Z↓ | Pitch↓ | Yaw↓ | 离散 LPIPS↓ | 离散 FID↓ | 连续 LPIPS↓ | TWE↓ | TDE↓ | OFE↓ | FVD↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| local4000，累计16000 | +2.719 | −0.040 | −0.097 | −0.630 | +0.0030 | +0.283 | +0.0035 | +0.838 | +0.748 | +0.100 | −15.450 |
| local7550，累计19550 | −0.017 | +0.007 | +0.073 | +0.161 | +0.0007 | +0.804 | +0.0019 | +0.462 | +0.414 | +0.057 | −4.700 |
| final 更好地图数 | 5/10 | 6/10 | 3/10 | 3/10 | 3/10 | 4/10 | 2/10 | 1/10 | 1/10 | 3/10 | 6/10 |

**定位的相对优势随训练阶段变化。** local4000 时 image-only 在十图上的 XY 均较高，Pitch 和 Yaw 则各有 8 图较低。到 final，image-only 的 XY 从 50.753 降到 46.317，追平标准 U2 的 46.334，两个角度优势却都消失。单看中间节点会高估截断直接路径对朝向的帮助。

**FVD 改善集中在原 3maps。** 下表从本次 Seen-10 的逐图结果中按原 `de_ancient`、`de_dust2`、`de_nuke` 与其余七图分组。两组地图都参加了 Seen-10 训练，本表仅作事后分析。

| final 地图范围 | 标准 U2 FVD↓ | image-only FVD↓ | Δ FVD↓ | Δ 连续 LPIPS↓ | Δ TWE↓ | Δ TDE↓ |
|---|---:|---:|---:|---:|---:|---:|
| 原 3maps | 924.604 | 885.868 | −38.736 | +0.0038 | +0.413 | +0.407 |
| 其余 7 图 | 922.159 | 932.046 | +9.887 | +0.0010 | +0.482 | +0.418 |
| Seen-10 | 922.893 | 918.193 | −4.700 | +0.0019 | +0.462 | +0.414 |

原三图在 local4000 和 final 的 FVD 都逐图下降，但 final 三图各自的连续 LPIPS、TWE、TDE、OFE 均变差。全十图中，TWE 和 TDE 各有 9 图变差。FVD 的变化不足以证明帧间一致性提高，也不支持仅凭三图结果选定后续配方。相关指标局限可参见 Ge 等，*On the Content Bias in Fréchet Video Distance*（CVPR 2024）。

### 同预算下的取舍

- **标准 U2 与单阶段 exp39。** 累计 16000 步时，U2 的 XY 在十图都更低，连续 LPIPS、TWE、TDE 宏平均也较低。到 19550 步，XY 仍从 47.050 降至 46.334（8/10 图改善），Yaw 从 26.119 降至 26.008，但 Z、Pitch 略高，13 项生成指标均落后。连续 LPIPS、TWE 和 TDE 在十图上都更高。后半程 U2 的连续 PSNR 提升 0.061，exp39 提升 0.272，差距主要在后半程拉开。对照包含优化器重置和学习率路径差异，只能说明完整路线的取舍。
- **标准 U2 与其他辅助配方。** 在四个同预算 exp40 分支中，标准 U2 的 final Yaw 最低，连续生成除 FVD 外的 7 项指标均最优。P4 的 Pitch 和离散 FID 略优。相比 U2，叠加 P4 的 both 取得最低 XY／Z（46.290／2.853），但仅降低 0.044／0.018，Yaw 增加 0.250、FID 增加 0.495、FVD 增加 17.901，13 项生成指标全部变差。优先改善单独 U2 的生成表现，再考虑组合。
- **梯度解释。** 先前[路径探针](CSGO_BENCHMARK_V2_GRADIENT_DIAGNOSTICS.md#aux-loc-paths-20261202)使用的是额外预算 `exp40_1_s2_both@6000`。在该 128 条样本窗口中，图像路径对生成主梯度的负投影更大。image-only 保留了这条路径，并且移除另一分量也会改变总梯度大小。此次同配方结果不支持“始终截断评价器直接路径就能改善生成”的假设。标准 U2 在两个节点的实测见[下节](#exp40-u2-next-20261219)。

### 候选权重与诊断前的假设

从[标准 U2 日志](outputs/csgo_1b/exp40_s2_U2/trainer_state.json)和[image-only 日志](outputs/csgo_1b/exp40_s2_U2_imageonly/trainer_state.json)提取 `log_history` 中带 `loss` 的记录。ramp 后取 local510～7550，每 10 步一条，每组 705 条，排除最后重复的训练汇总。以下为日志统计量的算术均值，不等同于全训练样本的分布。

| 实验 | aux-loc 权重 | 两候选平均损失差（大−小） | 平均 max(q) | 平均熵（自然对数） | 平均不确定性权重 |
|---|---:|---:|---:|---:|---:|
| `exp40_s2_U2` | 1 | 0.001987 | 0.500496 | 0.693132 | 0.5280 |
| `exp40_s2_U2_imageonly` | 1 | 0.002294 | 0.500573 | 0.693136 | 0.5378 |

[两候选责任权重](unilip/model/language_model/unified_unilip.py)按 `q = softmax(−loss / candidate_tau)` 计算。当前 `candidate_tau=1` 时，平均熵接近两候选均匀分配的 ln(2)≈0.693147。EM 对候选的区分很弱，但样本间的不确定性加权仍在生效。下节用相同候选对重算温度，区分候选选择和辅助损失强度的影响。

<a id="exp40-u2-next-20261219"></a>

## 2026-12-19：P0 后的 U2 续训与消融设计

[本机 P0 实测和复现命令](CSGO_BENCHMARK_V2_GRADIENT_DIAGNOSTICS.md#exp40-u2-p0-20261219)覆盖标准 U2 的 local4000／7550，每个节点用相同的 20 条训练样本。共享 LLM 上，U 对生成主梯度的相对投影为 +0.1594%／+0.0940%，对定位为 +0.9528%／+0.6403%。直接路径贡献了定位正投影的大部分，三组都保留 `legacy` 双路径。两个窗口各有 10/20 条样本的 U 对生成投影为负，最大的两条样本分别占逐样本 U 范数平方总和的 93.1%／86.6%。现有证据无法将后程生成指标落后归因于持续梯度冲突。0.5 是沿用[三图 U5](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#u5-aux05-20261027)的减权试验值，最优幅度仍需验证。

在同一批 U2 候选上，τ 从 1 改为 0.001 后，两个节点的平均 max(q) 分别从 0.5002／0.5003 升至 0.6118／0.6140，只有 1/20 和 2/20 对达到 0.95。这个温度能让候选权重拉开差距，支持进行[三图 U4](CSGO_BENCHMARK_V2_EXP32_3MAPS.md#stage2-pu-results-20261029)的十图复验。重算仅涉及 q，尚无 U4 训练结果。

| 执行优先级与命令 | 初始化 | aux-loc 权重 λ（local step） | candidate_tau | 新增更新 | 与标准 U2 比较的问题 |
|---|---|---|---:|---:|---|
| 1 · [exp40_s2_U2_decay](record.md#exp40-s2-u2-decay) | U2@4000 完整状态 | 继承前段，4000→7550 从 1 线性降至 0.5 | 1 | 3550 | 已有中期 XY 优势，能否只减后程权重就改善生成并保住定位 |
| 2 · [exp40_s2_U4](record.md#exp40-s2-u4) | exp39@12000 模型 | 0→503 从 0 升至 1，此后恒定 | 0.001 | 7550 | 保持 λ，只提高候选区分度，检查离散生成与姿态是否同时改善 |
| 3 · [exp40_s2_U5](record.md#exp40-s2-u5) | exp39@12000 模型 | 0→503 从 0 升至 0.5，此后恒定 | 1 | 7550 | 若早期减权也有效，与 decay 对比两种权重轨迹，判断中期定位收益能否保留 |

**统一设置。** 三组均为 `Lgen + 4 × Lloc + λ × U`，关闭 perception。沿用两个候选、unc_tau=1、`exp_sigma` 系数 5、共享定位噪声。命令使用 2 卡 × micro4 × GAS16，源 batch 128，seed 42。AdamW，基础与 LoRA 峰值 LR 2e−5，action connector／norm／projector 1e−4，warmup 252 步，余弦最低比例 0.1。Stage 2 统一按 7550 步调度，累计 19550 步。三组共新增 18650 步。

**U2_decay 如何复用累计 16000 步。** 起点为 `outputs/csgo_1b/exp40_s2_U2/checkpoint-4000/`，即 exp39 的 12000 步加标准 U2 的 4000 步。训练服务器需同时保留父目录的 `resolved_config.yaml`、`experiment_plan.json` 和该完整 checkpoint，含 DeepSpeed 各 rank 优化器分片、scheduler、Trainer 和 RNG。仅有模型权重无法延续原优化轨迹。首次 `train --execute` 不加 `--resume`，入口核对父组及运行参数，将该节点复制到子组独立目录（约 9.5 GiB）后恢复。保留原两卡布局、seed、minimal 数据路径及调度进度，无需再次读取 exp39 权重。子组已有完整 checkpoint 后用 `--resume` 恢复自己的最新节点。父组 final 不参与选点，父组文件保持不变。节省 4000/7550 ≈ 53.0% 的本组 Stage 2 更新数。

调度节点为 `[0, 503, 4000, 7550]`，对应 `[0, 1, 1, 0.5]`。沿用更新前的 global_step 取值，恢复时 λ=1，5775 时为 0.75，6000 时约 0.71831，最后一次更新使用 7549 时的约 0.50014，7550 为曲线端点。默认首次在 6000 保存并暂停，`--stop-after-step 0` 经过该点后继续至 final。

**U4／U5 保存策略。** [U4 完整命令](record.md#exp40-s2-u4)按 YAML 中的 `evaluation_steps` 依次训练、推理和评测。当前在 4000 和 final 评测，1500／3000／5500／7000 仅保存。单独首次执行 train 且不指定暂停点时，U4 在首个保存点 1500 暂停。U5 沿用 2000／4000／6000／7550 保存和首次默认 2000 暂停。

**自定义节点。** exp40 入口读取各组 YAML 的 `training_checkpoint_steps` 和 `evaluation_steps`。两个列表均支持多个 local step、`final` 和空列表，显式评测点会合并到保存计划。省略保存列表时每 2000 步及 final 保存，省略评测列表时仅评测保存计划中的 4000 和 final。显式列表不要求包含任何固定步数。未保存 final 时不会额外导出最终权重。已有实验从完整 checkpoint 恢复后只更新后续保存计划，历史结果可按当前评测列表选择已有节点。原 `exp40_1_s2_both` 在 YAML 显式保留 2000／4000／6000 三次评测。

**评测与判据。** 沿用 4000 和 7550 两个评测节点，定位 batch 32、生成 batch 16。decay 在 4000 直接引用标准 U2 的 test，缺失的 validation 从父组补齐，子组仅新增 final 评测。按 validation 的 XY、Yaw 与离散 LPIPS、FID 对照标准 U2，检查 Z、Pitch 和其他离散指标的代价。若生成改善且仍保留相对 exp39 的定位优势，优先保留该方案。test 完整报告定位、离散和连续生成，另列原三图及其余七图，防止少数地图主导 FVD。单阶段 exp39 作为整体路线对照，不能单独分离调度和辅助损失效应。

**状态。** 三组只完成配置与入口验证，未启动训练、推理或评测。本机已核对父 checkpoint 和分叉计划，实际双卡 DeepSpeed 恢复待首次运行确认。
