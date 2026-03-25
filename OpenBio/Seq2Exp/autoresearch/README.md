# Autoresearch For Seq2Exp

这个目录提供一个受控的自动研究工作区。

设计原则：

- `orgs/<name>/train.py` 是唯一主要可编辑面，也是完整实验程序。
- `orgs/<name>/program.md` 约束这个 `train.py` 应如何被修改。
- `runtime/` 只提供固定工具（解析、路径、模板），不承载研究策略。
- 训练产物统一写入 `outputs/autoresearch/`，不写回 `orgs/`。

## 快速开始

创建一个新工作区：

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
python autoresearch/prepare.py --name exp001
```

无 GPU 干跑一遍：

```bash
python autoresearch/orgs/exp001/train.py --dry-run
```

## 工作流

1. 用 `prepare.py` 生成一个新的 `org`
2. 修改这个 `org/train.py`
3. 视需要修改这个 `org/program.md`
4. 运行 `train.py`
5. 结果会追加到当前 `org/results.tsv`
