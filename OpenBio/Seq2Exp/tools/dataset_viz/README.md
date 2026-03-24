# dataset_viz

用于“按 train.py 同款配置路径”可视化 dataset。

## 你能看到什么

1. 全局概览  
- train/val/test 各自长度  
- 使用了哪个 dataset 配置、哪个 split、哪些 loader 参数

2. batch 结构  
- 打印前 N 个 batch  
- 递归显示每个字段的类型、shape、dtype、统计值（min/max/mean）

3. 单样本细节  
- 指定一条样本（index）  
- 展示每个字段的详细结构  
- 尝试识别 DNA 字段并打印“前/中/后”窗口，便于理解位置对应关系

## 快速运行

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
bash tools/dataset_viz/run_dataset_viz.sh
```

## 常改项

在 [run_dataset_viz.sh](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/dataset_viz/run_dataset_viz.sh) 顶部改：
- `OVERRIDES`：比如换 experiment/model
- `SPLIT`：`train/val/test`
- `BATCHES`：看几个 batch
- `SAMPLE_INDEX`：看哪条样本
- `DNA_WINDOW`：DNA 预览窗口长度
- `LOADER_BATCH_SIZE`：是否覆盖 batch size

## 直接命令行

```bash
python tools/dataset_viz/inspect_dataset.py \
  --config-dir configs \
  --config-name config \
  --overrides experiment=hg38/gene_express model=gene_express_bi_mamba dataset.data_dir=/your/data/path \
  --split train \
  --batches 2 \
  --sample-index 0
```
