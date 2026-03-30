# exp009 Notes

- 这是一个双细胞并行双卡实验，`GM12878` 与 `K562` 必须同时运行，各占一张 GPU。
- 默认基线模型改为 `GeneExpBiMamba`（caduceus with signals），只把它当作比较锚点，不要求后续继续沿用旧实现。
- 当前评估口径不是“真正只训练 1000 step”，而是“训练配置按 50000 step 长跑口径组织，但在 1000 step 提前停止并取该时刻结果比较”。
- 默认 `val_check_interval=200`，因此一个完整比较 run 会看到 `200/400/.../1000` 的检查点。
- `results.tsv` 主列继续写双细胞最差值，不做平均；额外保留 `gm12878_*`、`k562_*` 与 `dualcell_gate_*` 字段。
- keep 规则不变：`GM12878` 与 `K562` 各自都必须同时优于各自 baseline，才算真正过线。
- dual-cell gate 会优先读取当前 `results.tsv` 中本地生成的 `BiMamba with signals 50k-sched + 1k-stop` baseline；如果尚未生成，则暂时回退到 2026-03-28 导入的仓库原始 5k 双细胞结果：
  - `GM12878`: `test_mse=0.2090722471`, `test_mae=0.3445743918`, `test_pearson=0.8752347827`
  - `K562`: `test_mse=0.1950469613`, `test_mae=0.3249917328`, `test_pearson=0.8555711508`
- 这个 org 的重点是验证“50k 长跑调度下的前 1k 轨迹”是否比“把任务本身改成 1k 短跑”更能筛出合适模型。

## 2026-03-30 第 1 轮

- 想法：
  - 做一个 `SignalGuidedTokenLearnerBiMamba`，保留 `GeneExpBiMamba` 的 Caduceus 主干，但把原来的“中心 2kb 平均池化”替换成“信号引导的自适应 token proposal + token self-attention 读出”。
  - 让原始信号、平滑信号、边界强度和 promoter 中心偏置共同决定 token 权重，测试“多模态直接参与 token 形成”是否能在 1k step 早期轨迹上优于 baseline。
- 灵感来源：
  - `TokenLearner: What Can 8 Learned Tokens Do for Images and Videos?` 这类自适应少量 token 提取思路。
  - `Perceiver IO: A General Architecture for Structured Inputs & Outputs` 这类先压成少量 latent / token 再读出的思路。
- 主要改动：
  - 在 `train.py` 中新增本地模型 `SignalGuidedTokenLearnerBiMamba`。
  - 输入仍是 `seq + signals -> Caduceus`，但输出端不再固定取中心窗口均值。
  - 新增基于 `raw + smooth + boundary + center bias` 的 token 打分器，生成 `12` 个 learned tokens。
  - 额外保留 `2` 个 promoter anchor tokens，再用 `2` 层 token self-attention refine 后回归表达。
- 结果：
  - commit: `fa15dbc`
  - 双细胞汇总：`val_mse=0.328582`，`test_mse=0.328582`，`test_mae=0.455198`，`test_pearson=0.785190`，`dualcell_gate_pass=false`
  - `GM12878`: `test_mse=0.328582`，`test_mae=0.455198`，`test_pearson=0.810346`
  - `K562`: `test_mse=0.299369`，`test_mae=0.427332`，`test_pearson=0.785190`
  - 相比当前本地 baseline（`GM12878`: `0.236681 / 0.378269 / 0.858310`; `K562`: `0.241265 / 0.369581 / 0.817145`）两个细胞三项核心指标都更差。
- 失败判断：
  - 这版 token proposal 更像“在已有 hidden state 上做软读出重加权”，还没有真正形成稳定的多尺度 token 分工。
  - promoter 中心偏置过强，learned tokens 很可能过度向中心塌缩，导致 distal 信息在 1k step 里没有形成有效补偿。
  - 纯 soft token 权重没有显式的 scale competition / top-k proposal，早期优化可能比 baseline 的固定 pooling 更难。
- 下一轮更自然的方向：
  - 继续保留“多模态参与 token proposal”的主线，但把当前软权重读出改成“显式多尺度 span proposal + top-k 选择 / 稀疏路由”，避免 token 全部退化成中心附近的连续软池化。
