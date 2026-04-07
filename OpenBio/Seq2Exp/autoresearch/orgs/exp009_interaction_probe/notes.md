# exp009_interaction_probe

- 目的：单独验证把 `exp004` 的 interaction 融合思想最小化移植到 `GeneExpBiMamba / Caduceus with signals` 前端之后，`50k-sched + 1k-stop` 双细胞结果是否优于当前 baseline。
- 做法：只改输入融合层，不改 scheduler、训练预算、任务头和双细胞比较协议。
