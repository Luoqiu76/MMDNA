# MM Tokenize 0323

独立于现有 `prototype_search` 的 tokenizer 刷点目录。

- 不修改冻结快照目录
- 训练入口复用 `tools/quick_iter/run_quick_experiment.py`
- 调度、矩阵和分析独立放在本目录

启动：

```bash
bash tools/quick_iter/mm_tokenize_0323/run_mm_tokenize_0323_search.sh
```

