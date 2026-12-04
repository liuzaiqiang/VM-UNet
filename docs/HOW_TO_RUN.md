# VM-UNet 科研入口（2026-12-04）
状态：远程代码改造，GPU/真实数据尚未验收，不应直接长训。所有命令从项目根目录执行。
公共默认：项目上四级 data/Synapse、data/isic/target/ISIC2017 或 ISIC2018；预训练文件默认 pretrained_pth/vmamba/vmamba_small_e238_ema.pth（VMamba 子目录是新增约定，服务器实际目录未确认，允许 PRETRAINED_WEIGHT 覆盖）。
安装：CONDA_BASE=/实际/anaconda3 CONDA_ENV_PREFIX=/实际/anaconda3/envs/vmunet bash sh/install_vmunet.sh
安装日志在 logs；作者 wheel 来源见 README。如 ABI 不兼容，通过 CAUSAL_CONV_WHEEL、MAMBA_WHEEL 指定官方 wheel；不改 EMCAD 环境。
预检（每项先独立运行、观察日志）：
    SMOKE_TEST=1 BATCH_SIZE=32 SAVE_PNG=0 bash sh/start_train_synapse.sh
    SMOKE_TEST=1 BATCH_SIZE=32 bash sh/start_train_isic17.sh
    SMOKE_TEST=1 BATCH_SIZE=32 bash sh/start_train_isic18.sh
默认 smoke 只训练两 batch 和评估一病例，输出在 model_pth/SMOKE_TEST，不是正式指标；仍需完整验证。
通过预检后训练：
    bash sh/start_train_synapse.sh
    bash sh/start_train_isic17.sh
    bash sh/start_train_isic18.sh
队列（自动后台、支持重复种子）：
    TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 SAVE_LAST=1 bash sh/run_seed_queue.sh synapse 42 42 42
    bash sh/run_seed_queue.sh isic17 42 2222 3407
    bash sh/run_seed_queue.sh isic18 42 2222 3407
注意：TopN 阈值单位为百分数，80=80%；榜满严格超过末位才入榜。同分保留较早轮次。只在 Synapse 使用；作者 train-loss best 与监控榜独立。
自定义：SEED、MAX_EPOCHS、BATCH_SIZE、BASE_LR、IMG_SIZE、T_MAX、ETA_MIN、WEIGHT_DECAY、DROP_PATH、NUM_WORKERS、CUDA_VISIBLE_DEVICES、SAVE_LAST、SAVE_PNG、SMOKE_TEST。Shell CLI 还可覆盖。测试必须有同目录 config.json。
    CHECKPOINT=/实际路径/best.pth bash sh/start_test_synapse.sh
    CHECKPOINT=/实际路径/best.pth bash sh/start_test_isic17.sh
    CHECKPOINT=/实际路径/best.pth bash sh/start_test_isic18.sh
验证：FOREGROUND=1 bash sh/_launch.sh val isic17 --checkpoint /实际路径/best.pth
Synapse 的 val 和 test 均为同一 12 case；训练期间的评价和可选 TopN 监控保持原样，无独立评估。Synapse 正常训练结束后不再重新加载 best.pth、不执行最终自动测试；日志打印本次 best.pth 的绝对路径。需要测试时使用 CHECKPOINT=/实际路径/best.pth bash sh/start_test_synapse.sh（或显式指定其他候选权重），其同目录 config.json 用于恢复训练配置。ISIC2017/2018 仍在训练完成后自动加载本次运行目录的 best.pth 测试。
SAVE_LAST=0：不生成 last.pth；SAVE_LAST=1（默认）：所有训练轮次正常结束后、重新加载 best.pth 前，仅保存一次最后一轮权重，不逐轮保存或覆盖。提前中断或训练失败不保存 last.pth。队列的每个 seed 分别执行该规则；冒烟模式仅完成一轮且输出隔离。last.pth 为纯模型权重，不含 optimizer；不支持训练断点恢复，不能把它当恢复检查点。
原 train.py/train_synapse.py 保留供对照，不推荐直接用于正式对比；新入口使用作者网络和损失，但 ISIC 改为共享三划分。输出含 config.json、日志、epoch CSV、权重、逐样本指标、无损 NPZ 及可选 PNG。
