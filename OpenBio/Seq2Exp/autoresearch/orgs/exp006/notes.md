# exp006 Notes

- 在这里记录失败尝试、观察和下一轮计划。
- 当前默认 baseline 已切换为 `PeakAwareAdaptiveMaskSegmentationModel`，它只作为新的比较锚点，不应被机械照搬。
- 当前主线是显式多模态分词与 token 表征融合，不要退回到 `exp005` 那种 distribution + 学习 mask + 过滤词 的旧路径。
- 当前重点是 token proposal、token merge/split、token routing、token-level multimodal fusion，而不是继续微调 overlap threshold 之类旧分支。
- 可以参考 `anchor` 和 `peak aware` 过去的设计动机，但只作为启发，不要照搬旧架构。
- 参考时重点看它们如何利用多模态局部显著性、结构化压缩和多分辨率组织；不要再回到旧的 mask 生成逻辑。
- 当前统一比较口径是固定 `1000 global step`，并使用全量 `val/test`。
