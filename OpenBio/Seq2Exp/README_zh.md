# Seq2Exp 中文代码导读（按文件/文件夹）

本文档针对 `AIRS/OpenBio/Seq2Exp` 目录，逐项说明每个文件/文件夹的用途。

## 0. 可视化速览（建议先看）

### 0.1 整体架构图

```mermaid
flowchart LR
    U[用户命令<br/>python -m train ...] --> T[train.py]
    T --> H[Hydra配置系统<br/>configs/*]
    T --> D[DataModule<br/>src/dataloaders/genomics.py]
    T --> M[Model<br/>src/models/sequence/*]
    T --> K[Task<br/>src/tasks/tasks.py]
    T --> C[Callbacks<br/>src/callbacks/*]

    D --> DD[src/dataloaders/datasets/*]
    D --> DU[src/dataloaders/utils/*]
    M --> CAD[caduceus/*<br/>BiMamba/RCPS]

    H --> EXP[experiment/*.yaml]
    H --> MOD[model/*.yaml]
    H --> DAT[dataset/*.yaml]
    H --> OPT[optimizer/scheduler/*.yaml]

    K --> OUT[训练/验证/测试指标]
    C --> OUT
```

### 0.2 训练执行链路

```mermaid
sequenceDiagram
    participant S as Seq2Exp.sh/baselines.sh
    participant TR as train.py
    participant HY as Hydra
    participant DL as dataloaders
    participant MD as model
    participant TK as task
    participant PL as PyTorch Lightning

    S->>TR: python -m train experiment=... model=...
    TR->>HY: 解析并合并 configs
    TR->>DL: 实例化数据集与DataLoader
    TR->>MD: 按registry实例化模型
    TR->>TK: 实例化任务(损失/指标)
    TR->>PL: 组装Trainer并启动fit/test
    PL->>TK: 每步 forward + loss + metrics
    TK->>MD: encoder/model/decoder
```

### 0.3 配置覆盖关系（Hydra）

```mermaid
flowchart TD
    A[configs/config.yaml<br/>全局默认入口] --> B[experiment/hg38/*.yaml]
    B --> C1[dataset/*.yaml]
    B --> C2[model/*.yaml]
    B --> C3[task/*.yaml]
    B --> C4[optimizer/*.yaml]
    B --> C5[scheduler/*.yaml]
    B --> C6[callbacks/*.yaml]
    B --> C7[trainer/*.yaml]

    X[命令行覆盖<br/>如 model=gene_express_bimamba_MI_RNP<br/>dataset.cell_type=GM12878] --> B
    X --> C1
    X --> C2
```

## 1. 顶层目录与入口文件

- `README.md`：官方英文说明，包含论文链接、数据集下载、训练/评估命令。
- `README_zh.md`：本中文导读文档。
- `train.py`：主训练入口（Hydra + PyTorch Lightning），负责：配置解析、数据集/模型/任务实例化、训练/验证/测试流程、日志与回调。
- `Seq2Exp.sh`：复现实验脚本（Seq2Exp-soft 与 Seq2Exp-hard 两组设置）。
- `baselines.sh`：复现实验基线脚本（Enformer / Hyena / Mamba / Caduceus / EPInformer）。
- `install.sh`：环境安装脚本（conda + pytorch + 依赖包）。

## 2. 图片资源

- `images/`
- `images/causal_figure.jpg`：论文示意图（README 中展示）。

## 3. 配置系统（configs/）

### 3.1 全局配置

- `configs/config.yaml`：Hydra 全局主配置；定义默认组合入口、训练公共参数、wandb、hydra 输出目录等。

### 3.2 实验模板（experiment）

- `configs/experiment/hg38/gene_express.yaml`：基因表达主实验模板（训练器、数据、模型、优化器、scheduler 等组合）。
- `configs/experiment/hg38/gene_express_debug.yaml`：调试版模板（更易快速排错，warmup 常量调度等）。
- `configs/experiment/hg38/CAGE_pred_promo_enhan_inter.yaml`：EPInformer 任务模板（CAGE 预测 + promoter-enhancer 交互设置）。

### 3.3 数据配置（dataset）

- `configs/dataset/CAGE_pred.yaml`：`cage_pred` 数据模块基础参数（shuffle、workers 等）。
- `configs/dataset/promo_enhan_inter.yaml`：`promo_enhan_inter` 数据模块参数（数据路径、增强子数量、阈值等）。

### 3.4 模型配置（model）

- `configs/model/CAGE_promo_enhan.yaml`：EPInformer 模型超参（编码器层数、feature 使用方式等）。
- `configs/model/Enformer.yaml`：Enformer 封装模型配置（是否用预训练、是否冻结、特征维度）。
- `configs/model/gene_express_hyena.yaml`：Hyena 版基因表达模型配置。
- `configs/model/gene_express_mamba.yaml`：Mamba 版基因表达模型配置。
- `configs/model/gene_express_bi_mamba.yaml`：BiMamba（Caduceus 风格）版配置。
- `configs/model/gene_express_bimamba_MI_RNP.yaml`：Seq2Exp 关键配置（MI + RNP + 掩码学习相关参数最完整）。
- `configs/model/layer/hyena.yaml`：Hyena layer 级配置（滤波器、阶数、head、dropout 等）。

### 3.5 任务配置（task）

- `configs/task/gene_pred.yaml`：常规基因表达回归任务（`smooth_l1_loss`）。
- `configs/task/extract_rationale.yaml`：解释/掩码提取任务配置（选择性、连续性、KL 等损失权重）。

### 3.6 优化器配置（optimizer）

- `configs/optimizer/adam.yaml`：Adam。
- `configs/optimizer/adamw.yaml`：AdamW。
- `configs/optimizer/sgd.yaml`：SGD。

### 3.7 学习率调度配置（scheduler）

- `configs/scheduler/constant.yaml`：常量学习率。
- `configs/scheduler/constant_warmup.yaml`：常量 + warmup。
- `configs/scheduler/linear_warmup.yaml`：线性 warmup。
- `configs/scheduler/cosine.yaml`：余弦退火。
- `configs/scheduler/cosine_warmup.yaml`：HF 风格 cosine + warmup。
- `configs/scheduler/cosine_warmup_timm.yaml`：timm cosine 调度封装版本。
- `configs/scheduler/step.yaml`：StepLR。
- `configs/scheduler/multistep.yaml`：MultiStepLR。
- `configs/scheduler/plateau.yaml`：ReduceLROnPlateau。

### 3.8 训练器与加载器配置

- `configs/trainer/default.yaml`：常用 PyTorch Lightning Trainer 默认值。
- `configs/trainer/debug.yaml`：调试训练器参数。
- `configs/trainer/full.yaml`：Trainer 全参数模板（接近官方完整字段）。
- `configs/loader/default.yaml`：DataLoader 默认参数模板。

### 3.9 回调与流水线配置

- `configs/callbacks/base.yaml`：基础回调（学习率、计时、参数量统计）。
- `configs/callbacks/checkpoint.yaml`：模型保存策略（best/按 epoch 间隔）。
- `configs/callbacks/val_every_n_global_steps.yaml`：按 global step 做额外验证。
- `configs/callbacks/rich.yaml`：rich 控制台显示。
- `configs/callbacks/gpu_affinity.yaml`：GPU 亲和性配置占位。
- `configs/callbacks/wandb.yaml`：W&B 扩展回调配置（代码/ckpt上传、可视化）。
- `configs/pipeline/CAGE_pred.yaml`：CAGE 任务的一体化组合管线（trainer/optimizer/scheduler/callbacks）。

## 4. Caduceus 相关模块（caduceus/）

- `caduceus/__init__.py`：导出 Caduceus 的 config/model/tokenizer。
- `caduceus/configuration_caduceus.py`：定义 `CaduceusConfig` 与 `ExtendedMambaConfig`，扩展双向、RCPS、RNP、掩码学习等参数。
- `caduceus/modeling_caduceus.py`：Caduceus 主体建模（双向 Mamba 包装、embedding、backbone、HF model 接口）。
- `caduceus/modeling_rcps.py`：RCPS（反向互补等变）模块实现，如 `RCPSEmbedding`、`RCPSWrapper`、`RCPSLMHead`。
- `caduceus/tokenization_caduceus.py`：DNA 字符级 tokenizer（含碱基互补映射）。
- `caduceus/tests/test_rcps.py`：RCPS 单元测试，验证 embedding/block/lm head 的反向互补等变性。
- `caduceus/tests/`：测试目录。

## 5. 源码主干（src/）

### 5.1 包初始化

- `src/__init__.py`：空文件，用于声明 Python 包。
- `src/models/__init__.py`：空文件，声明模型包。
- `src/models/sequence/__init__.py`：空文件，声明序列模型子包。
- `src/dataloaders/datasets/__init__.py`：空文件，声明数据集子包。

### 5.2 工具层（src/utils）

- `src/utils/__init__.py`：导出配置工具函数。
- `src/utils/config.py`：配置与对象实例化工具（`instantiate`、list/dict 转换、OmegaConf 过滤）。
- `src/utils/registry.py`：全局注册表（optimizer/scheduler/model/layer/callback）。
- `src/utils/train.py`：训练辅助工具（logger、配置打印、保存配置、优化模块封装）。
- `src/utils/optim_groups.py`：参数分组与 weight decay 控制逻辑。
- `src/utils/optim/schedulers.py`：自定义 scheduler（CosineWarmup、InvSqrt、timm cosine 包装）。

### 5.3 回调（src/callbacks）

- `src/callbacks/params.py`：记录模型总参数/可训练参数/冻结参数数量。
- `src/callbacks/timer.py`：统计 step/epoch/validation 耗时。
- `src/callbacks/validation.py`：支持“每 N 个 global step 强制验证一次”。

### 5.4 数据模块（src/dataloaders）

- `src/dataloaders/__init__.py`：导入并注册 dataloader。
- `src/dataloaders/base.py`：数据模块基类 `SequenceDataset`、通用 collate 机制、loader 注册。
- `src/dataloaders/genomics.py`：主要数据模块实现（HG38、CAGE/交互任务数据装配、tokenizer 初始化、dataloader 构建）。
- `src/dataloaders/fault_tolerant_sampler.py`：可恢复训练用 sampler（断点重启后保持采样进度）。

#### datasets 子目录

- `src/dataloaders/datasets/hg38_dataset.py`：从 bed+fasta 采样序列的核心数据集；支持 MLM 与 reverse-complement 增强。
- `src/dataloaders/datasets/promo_enhan_inter.py`：promoter-enhancer 数据集（序列+距离+活性+HiC+RNA特征构建）。
- `src/dataloaders/datasets/dim2_datasets.py`：图结构/二维基因组数据集工具（含 Hi-C 图、多组学信号拼装）。
- `src/dataloaders/datasets/char_tokenizer.py`：通用字符级 tokenizer（HuggingFace 风格）。

#### utils 子目录

- `src/dataloaders/utils/dna.py`：DNA 序列与 one-hot 相互转换。
- `src/dataloaders/utils/epinformer.py`：EPInformer 数据预处理工具（promoter-enhancer 编码、特征拼接、位置信息生成）。
- `src/dataloaders/utils/hic.py`：Hi-C 文件读取、归一化、窗口裁剪与插值处理。
- `src/dataloaders/utils/mlm.py`：MLM 掩码采样函数。
- `src/dataloaders/utils/rc.py`：reverse-complement 工具函数。
- `src/dataloaders/utils/selene_utils.py`：来自 selene/orca 生态的辅助工具（含 memmap genome）。

### 5.5 任务层（src/tasks）

- `src/tasks/tasks.py`：任务抽象与执行骨架（loss、metric、torchmetrics、encoder-decoder 串接）。
- `src/tasks/metrics.py`：任务指标与损失函数集合（回归/分类/语言模型相关）。
- `src/tasks/custom_torchmetrics.py`：自定义 torchmetrics（Perplexity、NumTokens）。
- `src/tasks/encoders.py`：输入 encoder 的注册与实例化。
- `src/tasks/decoders.py`：输出 decoder 的注册与实例化。

### 5.6 模型层（src/models）

#### 通用神经网络组件（nn）

- `src/models/nn/__init__.py`：导出激活函数工厂。
- `src/models/nn/activation.py`：激活函数封装（含 GLU、ModReLU、Laplace 等）。
- `src/models/nn/utils.py`：模块包装工具（kwargs 透传、PassthroughSequential）。
- `src/models/nn/adaptive_softmax.py`：Adaptive Embedding / Adaptive Softmax 实现。

#### 序列模型（sequence）

- `src/models/sequence/GeneExpformer.py`：核心模型集合（GeneExpHyena / GeneExpMamba / GeneExpBiMamba / BiMambaMIRNP 及掩码学习逻辑）。
- `src/models/sequence/EPInformer.py`：EPInformer 模型实现（序列卷积 + 注意力编码 promoter-enhancer 关系）。
- `src/models/sequence/Enformer.py`：Enformer 封装模型（调用 `enformer_pytorch`，接回归头做表达预测）。
- `src/models/sequence/hyena.py`：Hyena 操作符与长卷积模块实现。
- `src/models/sequence/long_conv_lm.py`：长序列 backbone 组件（mixer/block 构建，供 Hyena/Mamba 类模型使用）。

### 5.7 底层算子（src/ops）

- `src/ops/fftconv.py`：FFT 卷积算子封装（含自定义 autograd，供 Hyena 等模块加速）。

## 6. 代码关系速览

- 入口：`train.py`。
- 配置来源：`configs/config.yaml` + `configs/experiment/...` 组合。
- 数据流：`src/dataloaders/genomics.py` 调用 `src/dataloaders/datasets/*` 与 `src/dataloaders/utils/*`。
- 模型流：`src/utils/registry.py` 根据 `configs/model/*.yaml` 映射到 `src/models/sequence/*`。
- 任务流：`src/tasks/tasks.py` 组织 encoder/model/decoder + loss/metrics。
- Caduceus 支持：`caduceus/*` 提供双向 Mamba 与 RCPS 能力。

## 7. 备注

- 该仓库 heavily 依赖 Hydra 配置组合，真正运行时行为主要由 YAML 覆盖决定。
- `configs/experiment/hg38/gene_express*.yaml` 中默认写的是 `/model: gene_express_former`，但当前 `configs/model/` 里没有同名文件；实际通常会在命令行里显式覆盖为 `gene_express_bimamba_MI_RNP`、`gene_express_bi_mamba`、`gene_express_hyena`、`gene_express_mamba` 等。
