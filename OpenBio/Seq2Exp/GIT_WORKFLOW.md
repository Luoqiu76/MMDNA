# Seq2Exp Git Workflow

仓库根目录是：

```bash
/data1/ytshi/AIRS
```

项目目录是：

```bash
/data1/ytshi/AIRS/OpenBio/Seq2Exp
```

当前默认策略：

- 上游远程仍保留为 `origin`，指向原始 AIRS 仓库。
- 本地开发放在独立分支，避免直接改 `main`。
- 实验产物默认不进 Git：
  - `OpenBio/Seq2Exp/outputs/`
  - `OpenBio/Seq2Exp/pretrained/`
  - `OpenBio/Seq2Exp/wandb/`

## 常用命令

查看当前项目状态：

```bash
git -C /data1/ytshi/AIRS status --short OpenBio/Seq2Exp
```

查看差异：

```bash
git -C /data1/ytshi/AIRS diff -- OpenBio/Seq2Exp
```

只提交当前项目代码：

```bash
git -C /data1/ytshi/AIRS add OpenBio/Seq2Exp
git -C /data1/ytshi/AIRS commit -m "your message"
```

同步上游 `main`：

```bash
git -C /data1/ytshi/AIRS fetch origin
git -C /data1/ytshi/AIRS rebase origin/main
```

如果只想看这个项目的提交历史：

```bash
git -C /data1/ytshi/AIRS log --oneline -- OpenBio/Seq2Exp
```
