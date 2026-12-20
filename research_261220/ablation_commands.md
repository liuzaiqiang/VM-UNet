# 命令（仓库根目录，Bash）
默认 00；同一条命令只改两个变量：
```bash
use_module1=0 use_module2=0 bash sh/run_seed_queue.sh synapse 42 43 44
use_module1=1 use_module2=0 bash sh/run_seed_queue.sh synapse 42 43 44
use_module1=0 use_module2=1 bash sh/run_seed_queue.sh synapse 42 43 44
use_module1=1 use_module2=1 bash sh/run_seed_queue.sh synapse 42 43 44
```
详细覆盖示例（作者 batch32，显存不足改8，所有对照统一；Synapse TopN 监控非独立测试）：
```bash
CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 \
DATA_ROOT=/data PRETRAINED_WEIGHT=/path/vmamba_small_e238_ema.pth \
BATCH_SIZE=32 MAX_EPOCHS=300 IMG_SIZE=224 BASE_LR=0.001 ETA_MIN=0.00001 WEIGHT_DECAY=0.01 T_MAX=100 DROP_PATH=0.2 NUM_WORKERS=0 USE_AMP=0 USE_PRETRAIN=1 \
SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 BEST_DICE_THRESHOLD=75 SAVE_LAST=1 \
use_module1=1 use_module2=1 MODULE1_GAIN=0.1 MODULE2_GAIN=0.1 MODULE1_WINDOW=3 MODULE2_WINDOW=3 MODULE1_TEMPERATURE=1 MODULE2_TEMPERATURE=1 \
bash sh/run_seed_queue.sh synapse 42 43 44

CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 ISIC_ROOT=/data/isic/vmunet/ISIC2017 PRETRAINED_WEIGHT=/path/vmamba_small_e238_ema.pth \
BATCH_SIZE=32 MAX_EPOCHS=300 IMG_SIZE=256 BASE_LR=0.001 ETA_MIN=0.00001 WEIGHT_DECAY=0.01 T_MAX=50 DROP_PATH=0.2 NUM_WORKERS=0 USE_AMP=0 USE_PRETRAIN=1 SELECTION_METRIC=loss \
use_module1=1 use_module2=1 MODULE1_GAIN=0.1 MODULE2_GAIN=0.1 MODULE1_WINDOW=3 MODULE2_WINDOW=3 MODULE1_TEMPERATURE=1 MODULE2_TEMPERATURE=1 \
bash sh/run_seed_queue.sh isic17 42 43 44

CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 ISIC_ROOT=/data/isic/vmunet/ISIC2018 PRETRAINED_WEIGHT=/path/vmamba_small_e238_ema.pth \
BATCH_SIZE=32 MAX_EPOCHS=300 IMG_SIZE=256 BASE_LR=0.001 ETA_MIN=0.00001 WEIGHT_DECAY=0.01 T_MAX=50 DROP_PATH=0.2 NUM_WORKERS=0 USE_AMP=0 USE_PRETRAIN=1 SELECTION_METRIC=loss \
use_module1=1 use_module2=1 MODULE1_GAIN=0.1 MODULE2_GAIN=0.1 MODULE1_WINDOW=3 MODULE2_WINDOW=3 MODULE1_TEMPERATURE=1 MODULE2_TEMPERATURE=1 \
bash sh/run_seed_queue.sh isic18 42 43 44

CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 DATA_ROOT=/data CHECKPOINT=/path/best.pth SAVE_PNG=1 bash sh/start_test_synapse.sh
CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 ISIC_ROOT=/data/isic/vmunet/ISIC2017 CHECKPOINT=/path/best.pth SAVE_PNG=1 bash sh/start_test_isic17.sh
CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 ISIC_ROOT=/data/isic/vmunet/ISIC2018 CHECKPOINT=/path/best.pth SAVE_PNG=1 bash sh/start_test_isic18.sh
```
测试自动恢复 config.json，不必再给开关；同目录必须保留配置。若设置开关必须与训练一致。
