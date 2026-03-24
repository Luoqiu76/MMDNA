# convergence_compare

用于在 `quick_iter` 下隔离完成以下流程：

1. baseline(auxloss) 长步数训练 + 全量 val/test，用于估计收敛步数  
2. 自动推断目标步数（略高于收敛）  
3. baseline(auxloss) 与当前最优 my_model（pre4_post2）在同一步数下做全量对比

## 入口

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
bash tools/quick_iter/convergence_compare/run_pipeline.sh
```

全程前台运行，可直接看到进度日志。

## 默认参数

- `GPU_IDS=7`
- `MAX_CALIB_STEPS=2000`
- `VAL_CHECK_INTERVAL=50`
- `LIMIT_VAL_BATCHES=1.0`
- `LIMIT_TEST_BATCHES=1.0`
- 平台期规则：连续 `4` 次验证改进 `<0.5%`
- `target_step = ceil(converged_step * 1.10 / 50) * 50`，截断到 `[200, 2000]`

## 常用运行模式

### 1) dry-run（只做命令和配置检查，不训练）

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
DRY_RUN=1 bash tools/quick_iter/convergence_compare/run_pipeline.sh
```

### 2) smoke（小规模流程打通）

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
SMOKE=1 bash tools/quick_iter/convergence_compare/run_pipeline.sh
```

### 3) 正式跑

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
MAX_CALIB_STEPS=2000 GPU_IDS=7 bash tools/quick_iter/convergence_compare/run_pipeline.sh
```

## 输出目录

输出统一到：

`outputs/quick_iter/convergence_compare/<timestamp>/`

包含：

- `stageA_baseline_calib/`
- `stageC_baseline_final/`
- `stageC_my_model_final/`
- `convergence_decision.json`
- `compare_summary.json`
- `compare_summary.md`

