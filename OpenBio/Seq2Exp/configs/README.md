# configs 配置总览（分层注释版）

这份文档的目标是让你在排错时可以按层级快速定位：

1. 先看“哪个配置文件在生效”；
2. 再看“这个文件控制了训练流程中的哪一段”；
3. 最后看“每个参数具体影响什么行为”。

---

## 1. 总调用链（配置是怎么被用起来的）

### 1.1 顶层入口
- 文件: `configs/config.yaml`
- 作用: 全局根配置，定义 `defaults` 组合规则，以及 `train/wandb/hydra` 等全局字段。
- 调用路径:
  - `train.py` 启动后读取 Hydra 配置树。
  - `defaults -> experiment: xxx` 决定实际加载哪个实验配置。

### 1.2 组件实例化路径
- 模型:
  - 由 `config.model` 驱动；
  - 在 `train.py` 的 `SequenceLightningModule.setup()` 中实例化；
  - 若 `model.config._target_` 存在，会先 `hydra.utils.instantiate(model.config)`，再把这个 config 对象传给模型类。
- 任务:
  - 由 `config.task` 决定；
  - 在 `setup()` 中通过 `tasks.registry` 实例化。
- 数据集:
  - 由 `config.dataset` 决定；
  - 在 `SequenceDataset` / dataloader 系统中按 `_name_` 注册名加载。
- 回调与 Trainer:
  - 由 `config.callbacks` 和 `config.trainer` 决定；
  - 在 `create_trainer()` 中逐项实例化。

### 1.3 `_name_` 的意义
- `_name_` 是 registry 的键，不是任意字符串。
- 映射关系在 `src/utils/registry.py`，例如:
  - 模型 `_name_`: `GeneExpBiMamba`, `GeneExpMamba`, `GeneExpHyena`, `EPInformer`, `Enformer`, `GenomicSpanTokenizer`
  - 优化器 `_name_`: `adam`, `adamw`, `sgd`
  - 学习率调度器 `_name_`: `cosine_warmup_timm` 等。

---

## 2. 目录层级职责

- `configs/config.yaml`
  - 全局根配置，最上层入口。
- `configs/experiment/*`
  - 实验级组合与覆盖，通常是你实际运行时最常改的文件。
- `configs/pipeline/*`
  - 一组基础组件组合模板（trainer/loader/optimizer/scheduler/callbacks）。
- `configs/model/*`
  - 模型结构参数。
- `configs/dataset/*`
  - 数据模块参数。
- `configs/task/*`
  - 任务与损失定义。
- `configs/optimizer/*`
  - 优化器参数。
- `configs/scheduler/*`
  - 学习率调度策略。
- `configs/trainer/*`
  - Lightning Trainer 行为。
- `configs/callbacks/*`
  - 回调行为（checkpoint、lr monitor、参数统计等）。
- `configs/loader/*`
  - DataLoader 公共参数。

---

## 3. 文件级注释（每个文件做什么、控制什么、怎么被调用）

## 3.1 根配置

### `config.yaml`
- 作用:
  - 定义全局默认组合入口（必须通过 `experiment` 指向一个实验文件）。
  - 提供通用 `train`、`wandb`、`hydra`、`sys_set` 选项。
- 关键字段:
  - `defaults`
    - `experiment: ???` 必填，指定实验配置文件。
  - `train`
    - `seed`: 全局随机种子。
    - `interval`: 日志/调度器统计周期（step 或 epoch），通常由 scheduler 文件补齐。
    - `monitor`, `mode`: checkpoint 与 plateau 调度器监控指标和方向。
    - `ema`: 是否做指数滑动平均模型。
    - `test`: 训练后是否自动测试。
    - `state.mode / n_context / n_context_eval`: 序列状态传递策略（RNN/Mamba 类场景）。
    - `ckpt`: 恢复训练的 checkpoint 路径。
    - `pretrained_model_path`: 启动时加载预训练权重路径。
    - `pretrained_model_state_hook`: 加载 state_dict 前的处理 hook。
    - `post_init_hook`: 模型实例化后调用某方法。
    - `single_CV / num_fold_CV / only_test / evaluate / only_test_model_path`: 交叉验证与只测试流程控制。
  - `wandb`
    - `project/group/name/mode/id`: 实验日志组织。
  - `hydra.run.dir`
    - 每次运行输出目录模板。
  - `sys_set.num_threads`
    - 线程设置。
- 调用:
  - 作为全局配置树根节点，所有实验均继承。

---

## 3.2 实验配置（你最常改）

### `experiment/hg38/gene_express.yaml`
- 作用:
  - gene expression 主实验配置。
  - 组合 trainer/optimizer/task/dataset/model/scheduler 并做实验覆盖。
- 默认组合:
  - `trainer: default`
  - `optimizer: adamw`
  - `task: gene_pred`
  - `dataset: promo_enhan_inter`
  - `model: gene_express_former`（注意: 当前 `configs/model/` 下没有同名文件，需确认是否为历史命名）
  - `scheduler: cosine_warmup_timm`
- 参数组:
  - `loader.num_workers/pin_memory/drop_last`: DataLoader 行为。
  - `trainer.*`: GPU 数、精度、梯度累计、最大步数、验证频率等。
  - `dataset.*`:
    - `dataset_name/expr_type/cell_type/seq_range/tokenizer_name`: 数据来源与任务范围。
    - `pretrained_model/pretrained_model_name`: 是否加载预训练 Caduceus。
    - `batch_size/batch_size_eval`: 训练与评估 batch。
    - `zero_dist/zero_activity/zero_hic/omit_enhancers/only_seqs`: 输入裁剪与 ablation 控制。
  - `model.config.seq_range`: 将数据长度注入模型配置。
  - `scheduler.*`: timm cosine warmup 超参。
  - `optimizer.*`: 学习率、权重衰减、动量参数。
  - `train.*`: 指标监控、全局 batch、CV 策略。
- 调用:
  - `python train.py experiment=hg38/gene_express` 这类命令时生效。

### `experiment/hg38/gene_express_debug.yaml`
- 作用:
  - gene expression 调试版实验。
- 与主实验差异:
  - scheduler 改为 `constant_warmup`；
  - `trainer.max_steps = -1`（按 epoch）；
  - `scheduler.num_warmup_steps = 5000`；
  - `train.remove_test_loader_in_eval=False`（调试时更容易看测试输出）。
- 调用:
  - 调试跑通流程、验证配置拼接是否正确。

### `experiment/hg38/CAGE_pred_promo_enhan_inter.yaml`
- 作用:
  - EPInformer/CAGE 预测任务实验配置。
- 参数组:
  - `defaults`:
    - `pipeline: CAGE_pred`
    - `dataset: promo_enhan_inter`
    - `model: CAGE_promo_enhan`
    - `override scheduler: constant`
  - `task._name_ = pe_inter`: 使用 PEInterTask。
  - `dataset.*`: CAGE/EPInformer 任务相关数据参数。
  - `model.*`: `EPInformer_v2` 的结构参数（`n_encoder/out_dim/head`）。
  - `trainer/optimizer/train`: 训练控制。
- 调用:
  - CAGE promoter-enhancer 任务入口。

---

## 3.3 pipeline

### `pipeline/CAGE_pred.yaml`
- 作用:
  - CAGE 任务基础模板，统一给出 trainer/optimizer/scheduler/callbacks/loader。
- 参数:
  - `defaults`: 组合公共模块；
  - `loader.*`: 从 `dataset.*` 引用 workers/pin/drop_last。
- 调用:
  - 在 experiment 文件里被 `- /pipeline: CAGE_pred` 引入。

---

## 3.4 dataset

### `dataset/promo_enhan_inter.yaml`
- 作用:
  - promoter-enhancer 数据模块参数。
- 参数:
  - `_name_`: `promo_enhan_inter`，用于 dataloader registry。
  - `shuffle/num_workers/drop_last/pin_memory`: DataLoader 基础项。
  - `data_folder`: 数据根目录。
  - `distance_threshold/hic_threshold`: PE 样本筛选阈值。
  - `n_enhancers`: 每个样本增强子数量上限。
  - `k_fold`: 交叉验证 fold 标识（`train.py` 里可动态覆盖）。
- 调用:
  - 被 experiment 引入后用于构建 datamodule。

### `dataset/CAGE_pred.yaml`
- 作用:
  - CAGE 预测数据模块基本参数。
- 参数:
  - `_name_ = cage_pred`：registry 键。
  - `shuffle/num_workers/drop_last/pin_memory`：DataLoader 行为。

---

## 3.5 task

### `task/gene_pred.yaml`
- 作用:
  - 基因表达回归任务定义。
- 参数:
  - `_name_ = gene_expression`：映射到 `GeneExpTask`。
  - `loss._name_ = smooth_l1_loss`：主损失函数。

### `task/extract_rationale.yaml`
- 作用:
  - rationale 提取任务定义（在表达预测上叠加选择/连续性/KL 等约束）。
- 参数:
  - `_name_ = extract_rationale`
  - `loss._name_ = extract_rationale_loss`
  - `select_weight/continuity_weight/bio_mask_weight/kl_loss_weight`：各辅助损失权重。

---

## 3.6 model

### `model/gene_express_bi_mamba.yaml`
- 作用:
  - `GeneExpBiMamba` 的 Caduceus 配置。
- 参数:
  - `_name_ = GeneExpBiMamba`
  - `config._target_ = caduceus.configuration_caduceus.CaduceusConfig`
  - 主结构:
    - `d_model/n_layer`: 隐藏维度与层数。
    - `interact`: 输入融合方式（`concat/no_signal`）。
    - `center_len`: 最终池化前的中心窗口长度。
  - 预训练:
    - `pretrained_model/pretrained_model_name/pretrained_freeze`
  - 输入维度:
    - `base_size/signal_size/rna_feat_dim/useRNAFeat/vocab_size`
  - Mamba SSM:
    - `ssm_cfg.*`: 状态维度、卷积核宽度、dt 初始化范围、fast path 等。
  - 数值稳定:
    - `rms_norm/fused_add_norm/residual_in_fp32/norm_epsilon`
  - 初始化:
    - `initializer_cfg.*`
  - 双向 Caduceus:
    - `bidirectional/bidirectional_strategy/bidirectional_weight_tie/rcps/complement_map`

### `model/gene_express_bimamba_MI_RNP.yaml`
- 作用:
  - `BiMambaMIRNP`（包含 mask/先验/后验机制）的完整超参配置。
- 参数分组:
  - 主体结构:
    - `d_model/enc_n_layer/gen_n_layer/center_len/interact/gen_signal`
  - 预训练:
    - `pretrained_model/pretrained_model_name/pretrained_freeze`
  - 辅助损失:
    - `aux_loss_kl/aux_loss_con`
  - gumbel 与采样:
    - `mask_threshold/mv_size/gumbel_temp/use_gumbel/beta_step`
    - `post_sample/sample_threshold/post_dist/post_hard_dist`
  - 先验约束:
    - `prior_signal/prior_beta/prior_weight/prior_scale_factor`
    - `marginal_mean/marginal_scale`
    - `use_include_list/include_alpha/mask_region_hard`
  - mask 结构:
    - `node_merge_mask/node_merge_range/merge_peak_mask/max_pool_size`
    - `pool_mask/merge_mask/top_mask_percent`
    - `test_top/test_top_percent/test_top_soft/test_soft/test_hard`
  - 输入与特征:
    - `base_size/signal_size/rna_feat_dim/useRNAFeat`
    - `use_bio_mask/use_peak_mask/only_x_sig/decouple_x/dist_param_grad`
  - Mamba/Caduceus 核心:
    - `vocab_size/ssm_cfg/rms_norm/fused_add_norm/residual_in_fp32/...`
  - 内嵌 encoder 子配置:
    - `encoder.*` 控制额外编码器结构（如 enhancer 个数、head、BN/LN 等）。

### `model/gene_express_mamba.yaml`
- 作用:
  - `GeneExpMamba`（ExtendedMambaConfig）配置。
- 参数:
  - 输入融合与特征:
    - `interact/use_bio_mask/base_size/signal_size/center_len/rna_feat_dim/useRNAFeat`
  - 主体结构:
    - `d_model/n_layer/vocab_size`
  - SSM 与归一化:
    - `ssm_cfg.* / rms_norm / fused_add_norm / residual_in_fp32 / pad_vocab_size_multiple`
  - 初始化:
    - `initializer_cfg.*`

### `model/gene_express_hyena.yaml`
- 作用:
  - `GeneExpHyena` 配置。
- 参数:
  - 主体结构:
    - `d_model/n_layer/d_inner/vocab_size`
  - dropout 与内存:
    - `resid_dropout/embed_dropout/checkpoint_mixer/checkpoint_mlp`
  - 数值:
    - `fused_mlp/fused_dropout_add_ln/residual_in_fp32/pad_vocab_size_multiple`
  - `layer` 子配置:
    - `_name_=hyena`，其余项控制 Hyena filter（`filter_order/local_order/l_max/modulate/w/lr` 等）。
  - 输入任务字段:
    - `interact/use_bio_mask/base_size/signal_size/center_len/rna_feat_dim/useRNAFeat`

### `model/CAGE_promo_enhan.yaml`
- 作用:
  - `EPInformer_v2` 的配置。
- 参数:
  - `_name_ = EPInformer`
  - `base_size`: promoter base 通道数。
  - `n_enhancers`: 每基因 enhancer 数。
  - `useBN/useLN`: 归一化开关。
  - `usePromoterSignal/useFeat/n_extraFeat`: 信号与额外特征输入开关。

### `model/Enformer.yaml`
- 作用:
  - `GeneEnformer` 模型配置。
- 参数:
  - `config._target_ = src.models.sequence.Enformer.EnformerConfig`
  - `use_pretrain/freeze`: 是否用预训练并冻结。
  - `d_model/rna_feat_dim/useRNAFeat`: 结构与输入特征维度。

### `model/genomic_span_tokenizer.yaml`
- 作用:
  - `GenomicSpanTokenizerModel` 配置（多尺度 span + latent 聚合）。
- 参数:
  - 输入/主干:
    - `seq_in_dim/epi_in_dim/d_model/backbone_name/backbone_layers`
  - span 构造:
    - `span_sizes/stride_ratio`
  - 聚合器:
    - `num_latent_tokens/cross_attention_layers/self_attention_layers/num_attention_heads`
  - 聚合后 backbone:
    - `post_token_backbone/post_token_backbone_layers/post_token_num_heads`
  - 头部:
    - `dropout/num_outputs/use_rna_feat/rna_feat_dim`

### `model/layer/hyena.yaml`
- 作用:
  - 通用 Hyena layer 参数模板。
- 参数:
  - 长度和结构:
    - `l_max/order/filter_order/num_heads/num_blocks/inner_factor`
  - 运算路径:
    - `fused_bias_fc/outer_mixing/post_order_ffn/jit_filter`
  - 滤波与激活:
    - `filter_dropout/filter_cls/short_filter_order/activation/dropout`

---

## 3.7 optimizer

### `optimizer/adam.yaml`
- 作用: Adam 优化器默认参数。
- 参数:
  - `_name_ = adam`
  - `lr`
  - `betas`

### `optimizer/adamw.yaml`
- 作用: AdamW 优化器默认参数。
- 参数:
  - `_name_ = adamw`
  - `lr`
  - `weight_decay`
  - `betas`

### `optimizer/sgd.yaml`
- 作用: SGD 优化器默认参数。
- 参数:
  - `_name_ = sgd`
  - `lr`
  - `momentum`
  - `weight_decay`

---

## 3.8 scheduler

### `scheduler/constant.yaml`
- 作用: 常数学习率。
- 参数:
  - `train.interval = epoch`
  - `scheduler._name_ = constant`

### `scheduler/constant_warmup.yaml`
- 作用: 先 warmup，再常数学习率。
- 参数:
  - `train.interval = step`
  - `_name_ = constant_warmup`
  - `num_warmup_steps`

### `scheduler/cosine.yaml`
- 作用: 余弦退火（epoch 级）。
- 参数:
  - `_name_ = cosine`
  - `T_max`
  - `eta_min`

### `scheduler/cosine_warmup.yaml`
- 作用: 先 warmup，再 cosine（step 级）。
- 参数:
  - `_name_ = cosine_warmup`
  - `num_warmup_steps`
  - `num_training_steps`

### `scheduler/cosine_warmup_timm.yaml`
- 作用: timm 风格 cosine warmup。
- 参数:
  - `_name_ = cosine_warmup_timm`
  - `t_in_epochs/t_initial/lr_min/warmup_lr_init/warmup_t`

### `scheduler/linear_warmup.yaml`
- 作用: 线性 warmup + 线性衰减。
- 参数:
  - `_name_ = linear_warmup`
  - `num_warmup_steps`
  - `num_training_steps`

### `scheduler/multistep.yaml`
- 作用: 多阶段阶梯衰减。
- 参数:
  - `_name_ = multistep`
  - `milestones`
  - `gamma`

### `scheduler/plateau.yaml`
- 作用: 指标停滞时降学习率。
- 参数:
  - `_name_ = plateau`
  - `mode = ${train.mode}`
  - `factor/patience/min_lr`
  - `train.monitor` 必须设置。

### `scheduler/step.yaml`
- 作用: 每 `step_size` 乘 `gamma`。
- 参数:
  - `_name_ = step`
  - `step_size`
  - `gamma`

---

## 3.9 trainer

### `trainer/default.yaml`
- 作用:
  - 常用 Lightning Trainer 默认值。
- 参数:
  - `_target_ = pytorch_lightning.Trainer`
  - `devices/accelerator/accumulate_grad_batches/max_epochs`
  - `gradient_clip_val/log_every_n_steps`
  - `limit_train_batches/limit_val_batches/num_sanity_val_steps`

### `trainer/debug.yaml`
- 作用:
  - 调试训练行为（小数据比例、少 epoch）。
- 参数:
  - 继承 `default`；
  - 覆盖 `max_epochs/limit_*_batches/fast_dev_run/...`。

### `trainer/full.yaml`
- 作用:
  - 列出更完整的 Trainer 全参数模板，便于显式控制。
- 参数:
  - 覆盖 Lightning 绝大部分 trainer 选项（precision、distributed、profiling 等）。

---

## 3.10 callbacks

### `callbacks/base.yaml`
- 作用:
  - 常用基础回调组合。
- 参数:
  - `learning_rate_monitor.logging_interval = ${train.interval}`
  - `timer.step/inter_step/epoch/val`
  - `params.total/trainable/fixed`

### `callbacks/checkpoint.yaml`
- 作用:
  - 模型保存策略（最佳模型 + 周期保存）。
- 参数:
  - `model_checkpoint.*`: 按 `train.monitor` 保存 top-k。
  - `model_checkpoint_every_epoch.*`: 每 N epoch 额外保存。

### `callbacks/gpu_affinity.yaml`
- 作用:
  - GPU affinity 回调开关。
- 参数:
  - `gpu_affinity._name_ = gpu_affinity`

### `callbacks/rich.yaml`
- 作用:
  - rich 输出样式配置。
- 参数:
  - `rich_model_summary.max_depth`
  - `rich_progress_bar.refresh_rate_per_second`

### `callbacks/val_every_n_global_steps.yaml`
- 作用:
  - 每隔固定全局步数触发验证。
- 参数:
  - `val_every_n_global_steps.every_n`

### `callbacks/wandb.yaml`
- 作用:
  - WandB 扩展回调（watch、上传代码/ckpt、可视化）。
- 参数:
  - `watch_model.log/log_freq`
  - `upload_code_as_artifact.code_dir`
  - `upload_ckpts_as_artifact.ckpt_dir/upload_best_only`
  - `log_image_predictions.num_samples`

---

## 3.11 loader

### `loader/default.yaml`
- 作用:
  - DataLoader 默认参数模板。
- 参数:
  - `num_workers`: 默认取 CPU 亲和核心数。
  - `pin_memory`
  - `drop_last`

---

## 4. 排错时建议的定位顺序

1. 先确认最终激活的是哪个实验文件:
   - `experiment=...`
2. 再确认 experiment 里 `defaults` 拉了哪个 `model/dataset/task/scheduler`。
3. 检查 model 的 `_name_` 是否在 `src/utils/registry.py` 里存在映射。
4. 若 model 有 `config._target_`，确认 config 类字段是否和当前代码版本兼容。
5. 查看 `train.monitor/mode/interval` 与 scheduler、checkpoint 是否一致。

---

## 5. 你当前仓库的一个显式注意点

- `experiment/hg38/gene_express.yaml` 与 `gene_express_debug.yaml` 里默认写的是:
  - `- /model: gene_express_former`
- 但 `configs/model/` 目录当前没有 `gene_express_former.yaml`。
- 如果你直接用这两个实验文件运行，请先确认:
  - 是否有历史分支文件未同步；
  - 或改成存在的模型配置名（如 `gene_express_bi_mamba` / `gene_express_mamba` / `genomic_span_tokenizer`）。

