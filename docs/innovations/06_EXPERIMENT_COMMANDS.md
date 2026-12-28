# 实验入口

仓库根目录运行。各代码块独立，按实际机器设置 Conda 和 GPU。先以前台 SMOKE_TEST=1 MAX_TRAIN_BATCHES=2 MAX_EVAL_CASES=1 小跑，成功后去掉这三个设置。示例参数依据 _launch.sh，未强制为原论文参数。单次训练把队列末行换成 SEED=42 bash sh/start_train_数据集.sh。测试时替换 CHECKPOINT，保留同目录 config.json。省略开关可从配置恢复，显式开关、增益、阶段列表冲突会报错。历史无 innovation 字段默认 E0。

项目目录上四级为共享根目录。数据根 DATA_ROOT 默认其下 data，PRETRAINED_WEIGHT 默认其下 pretrained_pth/vmamba/vmamba_small_e238_ema.pth。Synapse 使用 Synapse/train_npz、Synapse/test_vol_h5、Synapse/lists/lists_Synapse（兼容 list_Synapse）；ISIC 优先 isic/vmunet/ISIC2017 或 ISIC2018，兼容数据根下 isic2017、isic17 等；ColonDB 使用 polyp/target/ColonDB 的 train、val、test，各含 images 和 masks。

## 运行约定

- MODULE1/2/3 分别对应 A/B/C，默认全关。每项支持 _ENABLED、_GAIN、_STAGES。阶段默认值见各模块文档。配置归档在 config.json，输出按分支、ABC 组合和时间隔离。
- Synapse 的 Top-N 在启动脚本默认关闭，示例显式开启。Dice 降序，阈值 80 表示 80%，同分优先早期，Best 独立门槛 BEST_DICE_THRESHOLD 默认 75。改按训练损失时使用 SELECTION_METRIC=loss，去掉 TOP_N_THRESHOLD，可单设 TOP_N_LOSS_THRESHOLD。保留每轮 Dice、候选完整评估、Best、Last 和独立测试策略。
- 后台用 FOREGROUND=0。日志及 PID 看 logs。队列 CONTINUE_ON_ERROR 默认 0。测试默认单进程读数据，PNG_GC_INTERVAL=25。无图测试设 SAVE_PNG=0。USE_AMP 仅 Synapse 可开启。
- 其他覆盖项包括 CONDA_ENV_NAME、SKIP_CONDA、CUDA_DEVICE、PYTHONHASHSEED（由 SEED 派生）、ETA_MIN、T_MAX、DROP_PATH、USE_PRETRAIN、OUTPUT_ROOT、RUN_DIR（空目录）、ROOT_PATH、VOLUME_PATH、LIST_DIR、ISIC_ROOT、COLON_ROOT、USE_AUGMENTATION、THRESHOLD、PRED_NORMALIZE、SAVE_LAST、SAVE_PROBABILITY。完整参数与默认值查看 sh/_launch.sh、research_run.py 中 arg_parser 和 resolve。

## synapse

### E0 · 000

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E1 · 100

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E2 · 010

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E3 · 001

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E4 · 110

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E5 · 101

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E6 · 011

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### E7 · 111

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=224 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

### 单权重测试

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
CHECKPOINT=/请替换为实际路径/epoch.pth \
SAVE_PNG=1 \
bash sh/start_test_synapse.sh
```

## isic17

### E0 · 000

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E1 · 100

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E2 · 010

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E3 · 001

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E4 · 110

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E5 · 101

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E6 · 011

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### E7 · 111

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic17 42 43 44
```

### 单权重测试

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
CHECKPOINT=/请替换为实际路径/epoch.pth \
SAVE_PNG=1 \
bash sh/start_test_isic17.sh
```

## isic18

### E0 · 000

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E1 · 100

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E2 · 010

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E3 · 001

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E4 · 110

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E5 · 101

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E6 · 011

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### E7 · 111

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=256 \
BATCH_SIZE=8 \
MAX_EPOCHS=300 BASE_LR=0.001 WEIGHT_DECAY=0.01 \
bash sh/run_seed_queue.sh isic18 42 43 44
```

### 单权重测试

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
CHECKPOINT=/请替换为实际路径/epoch.pth \
SAVE_PNG=1 \
bash sh/start_test_isic18.sh
```

## colondb

### E0 · 000

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E1 · 100

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=0 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E2 · 010

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E3 · 001

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E4 · 110

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=0 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E5 · 101

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=0 \
MODULE3_ENABLED=1 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E6 · 011

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=0 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### E7 · 111

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
MODULE1_ENABLED=1 \
MODULE2_ENABLED=1 \
MODULE3_ENABLED=1 \
IMG_SIZE=352 \
BATCH_SIZE=8 \
MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 \
bash sh/run_seed_queue.sh colondb 42 43 44
```

### 单权重测试

```bash
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/vmunet \
CUDA_VISIBLE_DEVICES=0 \
FOREGROUND=1 \
NUM_WORKERS=0 \
CHECKPOINT=/请替换为实际路径/epoch.pth \
SAVE_PNG=1 \
bash sh/start_test_colondb.sh
```
