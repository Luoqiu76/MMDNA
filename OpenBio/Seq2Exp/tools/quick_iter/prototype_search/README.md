# prototype_search

用于在 `quick_iter` 下自动筛选 12 个多模态原型，并按结果做第二、第三轮扩展。

## 入口

```bash
bash tools/quick_iter/prototype_search/run_prototype_search.sh
```

该命令会：
- 创建一个 controller tmux session；
- 自动检测空闲 GPU；
- 最多再用 2 张空闲 GPU；
- 自动跳过黑名单 GPU（当前固定跳过 `2` 和 `6`）；
- 为每张 GPU 创建一个 worker tmux session；
- 所有训练仍调用现有 `tools/quick_iter/run_quick_experiment.py`。
- 搜索结束后自动清理 worker session，controller session 也会自动退出。

## 常用模式

Dry-run：

```bash
DRY_RUN=1 bash tools/quick_iter/prototype_search/run_prototype_search.sh
```

Smoke：

```bash
SMOKE=1 SMOKE_CASES=2 SMOKE_STEPS=3 bash tools/quick_iter/prototype_search/run_prototype_search.sh
```

正式运行：

```bash
bash tools/quick_iter/prototype_search/run_prototype_search.sh
```

Stage2 迭代 pipeline（先 smoke 4 个新模型，再自动进入 full search）：

```bash
bash tools/quick_iter/prototype_search/run_stage2_scale_iteration.sh
```

该 pipeline 默认会额外避开当前节点上不健康的 `GPU 0/1`。如环境变化，可用
`EXTRA_BAD_GPU_INDICES=...` 覆盖。

## 输出

输出目录：

```text
outputs/quick_iter/prototype_search/<search_id>/
```

其中包含：
- `controller.log`
- `search_manifest.json`
- `leaderboard.csv`
- `leaderboard.md`
- `round1/`
- `round2/`
- `round3/`

## tmux

脚本启动后会打印：
- controller session 名称
- `run_dir`
- manifest 路径

attach controller：

```bash
tmux attach -t <controller_session>
```

worker session 名称会写入 `search_manifest.json`。
