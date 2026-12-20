# VM-UNet 科研入口（2026-12-04）
状态：远程代码改造，GPU/真实数据尚未验收，不应直接长训。所有命令从项目根目录执行。
公共默认：项目上四级 data/Synapse、data/isic/vmunet/ISIC2017 或 ISIC2018（作者预划分，ISIC_ROOT 可覆盖）；预训练文件默认 pretrained_pth/vmamba/vmamba_small_e238_ema.pth（VMamba 子目录是新增约定，服务器实际目录未确认，允许 PRETRAINED_WEIGHT 覆盖）。
安装：bash sh/install_vmunet.sh（自动探测 Conda Base，默认 Base/envs/vmunet）。自定义配置集中在 sh/env_config.sh 顶部，外部环境变量覆盖。安装与训练/测试共用同一解析方式；也可显式 CONDA_BASE=/实际/miniconda3 CONDA_ENV_PREFIX=/实际/envs/vmunet bash sh/install_vmunet.sh，后续训练须传相同覆盖值或写入共用配置。已有非脚本管理环境默认拒绝修改，确认后才设 ALLOW_EXISTING_ENV=1。VERIFY_GPU=0 仅用于无卡安装节点；默认执行实际 CUDA 算子和模型前反向测试。INSTALL_BACKGROUND=0 可前台安装。两个 Wheel 默认从项目上四级 wheels/vmunet 查找，或通过 CAUSAL_CONV_WHEEL/MAMBA_WHEEL 指定绝对路径；缺失自动从官方 GitHub release 下载精确匹配版本，不尝试源码编译。日志、PID、pip freeze 保存在 logs；不改 EMCAD/base 环境。
预检（每项先独立运行、观察日志）：
    SMOKE_TEST=1 BEST_DICE_THRESHOLD=0 BATCH_SIZE=32 SAVE_PNG=0 bash sh/start_train_synapse.sh
    SMOKE_TEST=1 BATCH_SIZE=32 bash sh/start_train_isic17.sh
    SMOKE_TEST=1 BATCH_SIZE=32 bash sh/start_train_isic18.sh
默认 smoke 只训练两 batch 和评估一病例，输出在 model_pth/SMOKE_TEST，不是正式指标；仍需完整验证。
通过预检后训练：
    bash sh/start_train_synapse.sh
    bash sh/start_train_isic17.sh
    bash sh/start_train_isic18.sh
队列（自动后台、支持重复种子）：
    SELECTION_METRIC=dice TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 SAVE_LAST=1 bash sh/run_seed_queue.sh synapse 42 42 42
    bash sh/run_seed_queue.sh isic17 42 2222 3407
    bash sh/run_seed_queue.sh isic18 42 2222 3407
注意：SELECTION_METRIC=loss 或 dice（建议明确传入），同时控制 Best 与 Synapse TopN。Synapse loss 为训练集平均 Loss，dice 为12病例 test_vol 作者病例/器官平均 Dice；ISIC loss 为验证 Loss，dice 为作者缩放空间全局 Dice。Best 不受 TopN 门槛约束。独立参数 BEST_DICE_THRESHOLD 默认75（百分数）：仅 SELECTION_METRIC=dice 时，历史新高且未舍入 Dice 严格大于门槛才保存 best.pth 和 best.json；恰好75%不保存，0关闭门槛（含 Dice=0），Loss 模式不受影响。低于门槛仍更新历史最佳值、日志和 CSV；正常结束写 best_observed.json（历史最佳轮次/值、是否保存 Best）。全部未达标时不生成 best.pth 或 best.json，不强制兜底、不影响 last.pth 或 TopN。ISIC 无 Best 时跳过自动最终测试并正常结束；独立测试不受此门槛限制。CLI 可用 --best-dice-threshold 70，队列可直接传 BEST_DICE_THRESHOLD=70。Dice 模式 TOP_N_THRESHOLD 默认80（最低百分数）；Loss 模式 TOP_N_LOSS_THRESHOLD 可选（最高原始 Loss，默认无门槛）；两类阈值不能混用。榜满严格优于末位才入榜，同分保留较早轮次。所有数据集、所有选择模式均固定每个 Epoch 完成后评价一次，无周期跳过；Synapse 每轮在12病例 test_vol 上只计算 Dice；仅满足 TopN 入榜条件时额外推理并计算 Dice/HD95/IoU/ASSD，独立测试仍计算完整指标；独立 Synapse test/val 日志固定输出 SYNAPSE_CASE_CLASS（每病例背景0及8个器官）、SYNAPSE_CASE_METRICS（8前景类病例均值）、SYNAPSE_CLASS_MEAN（9类跨病例均值）、SYNAPSE_TEST_SUMMARY（8前景类总体指标）。Dice/IoU 同时打印小数和百分数，HD95/ASSD 为网格单位；空掩膜沿用原协议，未定义 IoU/ASSD 显示 N/A 且不参与各自均值。背景距离额外计算仅在独立测试/验证执行，可能增加 CPU 耗时和内存；背景不参与原有总体指标、TopN 或 per_sample.csv。CASE_LOG_ENABLED=0 仅关闭诊断，不关闭指标明细；ISIC 每轮在作者共享 val/test 上计算 Loss/Dice（保留原指标口径）。正式训练每轮遍历完整评价集，SMOKE_TEST 仍按显式 MAX_EVAL_CASES 限制。Synapse 每轮 Dice 评价及候选完整评价分别输出 START/RESULT 日志与 synapse_evaluation_timing.csv，seconds 为该阶段完整评价墙钟耗时（包括数据读取、逐切片推理和指标计算）。validation_history.csv 保留原字段，未计算的指标为空；TopN 历史仍保存完整指标。候选采用第二次推理，避免同时缓存12个大体积；不改变 Dice 口径或模型选择策略。测试恢复原权重选择策略元数据。选择策略进入目录、config.json、best.json、TopN记录和日志。test_vol Dice 选择存在测试集选择偏差。
自定义：SEED、MAX_EPOCHS、BATCH_SIZE、BASE_LR、IMG_SIZE、T_MAX、ETA_MIN、WEIGHT_DECAY、DROP_PATH、NUM_WORKERS、CUDA_VISIBLE_DEVICES、SAVE_LAST、BEST_DICE_THRESHOLD、SAVE_PNG、SMOKE_TEST。Shell CLI 还可覆盖。测试必须有同目录 config.json。
    CHECKPOINT=/实际路径/best.pth bash sh/start_test_synapse.sh
    CHECKPOINT=/实际路径/best.pth bash sh/start_test_isic17.sh
    CHECKPOINT=/实际路径/best.pth bash sh/start_test_isic18.sh
验证：FOREGROUND=1 bash sh/_launch.sh val isic17 --checkpoint /实际路径/best.pth
Synapse 的 val 和 test 均为同一 12 case；训练期间每轮评价和可选 TopN 监控，无独立评估。Synapse 正常训练结束后不再重新加载 best.pth、不执行最终自动测试；有合格 Best 时日志打印本次 best.pth 的绝对路径，否则明确报告未保存。需要测试时使用 CHECKPOINT=/实际路径/best.pth bash sh/start_test_synapse.sh（或显式指定其他候选权重），其同目录 config.json 用于恢复训练配置。ISIC2017/2018 在训练完成后若存在合格 best.pth 则自动加载，在同一 val_loader 测试；无合格 Best 时跳过自动测试；独立测试脚本也使用 val。
SAVE_LAST=0：不生成 last.pth；SAVE_LAST=1（默认）：所有训练轮次正常结束后、重新加载 best.pth 前，仅保存一次最后一轮权重，不逐轮保存或覆盖。提前中断或训练失败不保存 last.pth。队列的每个 seed 分别执行该规则；冒烟模式仅完成一轮且输出隔离。last.pth 为纯模型权重，不含 optimizer；不支持训练断点恢复，不能把它当恢复检查点。
原 train.py/train_synapse.py 保留供对照，不推荐直接用于正式对比；新入口使用作者网络和损失，ISIC 已恢复作者预划分 train/val 两集合。输出含 config.json、日志、epoch CSV、权重、逐样本指标、无损 NPZ 及可选 PNG。

Loss 榜单示例：
    SELECTION_METRIC=loss TOP_N_ENABLED=1 TOP_N=5 bash sh/run_seed_queue.sh synapse 42 2222 3407
    SELECTION_METRIC=loss TOP_N_ENABLED=1 TOP_N_LOSS_THRESHOLD=0.3 bash sh/start_train_synapse.sh
ISIC Dice Best：
    SELECTION_METRIC=dice bash sh/start_train_isic17.sh

ISIC 数据必须先从作者 README 下载约7:3预划分包：https://github.com/JCruan519/VM-UNet#1-prepare-the-dataset 。只解压原划分，不从 EMCAD 重新抽样。ISIC_ROOT=/实际作者包根目录 可覆盖；此前 EMCAD 三划分产生的检查点不能在新协议下直接测试，请使用旧提交或重新训练。训练日志记录 train/val 数量及文件内容指纹，测试核对指纹。作者 val/test 共用，因此结果并非独立测试。

### 文件夹复制/WinSCP/压缩包部署
安装、训练、验证及测试完全不读取 .git、不调用 Git、不记录 Git commit，也不会因缺少 .git 输出警告。原作者列出的 torchaudio 不用于本项目，因已复现与 Mamba 同进程退出冲突，从新版安装和验收中去除；已经安装的 vmunet 环境无需重建，验收使用新版 sh/verify_vmunet_env.py，正常退出码必须为0。

Synapse TopN 权重统一命名为 epoch_210_dice_84.23_hd95_18.45.pth（示例）：Epoch 至少三位，Dice 百分数和 HD95 均保留两位小数。Loss/Dice 排名模式共用此格式；真实未舍入指标、排名依据和训练 Loss 仍记录于 synapse_topn.json 与 synapse_topn_history.csv，不以文件名舍入值排序。best.pth 和 last.pth 命名不变。

### 训练突然中断诊断
正式训练默认 BATCH_LOG_INTERVAL=0、CASE_LOG_ENABLED=0，不输出逐 batch/病例的 START/DONE、逐器官距离 START，也不执行这些细粒度计时及资源采样；保留每轮训练时间、Loss、LR、Dice 评价时间、TopN 完整评价、Best/Selection、CSV 和权重保存日志。Synapse 不再重复输出 EVAL，ISIC 保留 EVAL。独立测试/验证默认 CASE_LOG_ENABLED=1，仍显示病例进度；显式设0可关闭。故障排查时可用 BATCH_LOG_INTERVAL=1 CASE_LOG_ENABLED=1 bash sh/start_train_synapse.sh 恢复详细诊断，BATCH_LOG_INTERVAL=20 每20个 batch 记录一次（含 iter=0）。每轮不再重置或查询峰值显存，train_history.csv 不再包含 peak_mib。按需诊断的 resources 仍包含 Linux 进程 RSS 和 PyTorch allocated/reserved/peak_reserved（peak_reserved 为进程内累计峰值，不是每轮峰值；也不是整个显卡或服务器的总资源）。两个诊断参数写入 config.json。每个启动日志旁的 .pid 为实际 Python PID，.supervisor.pid 为监控进程，.exit 为已退出的状态码（137 可能 SIGKILL、139 可能 SIGSEGV、134 可能 SIGABRT；不能仅凭状态码判断 OOM）。队列仍按顺序等待；默认失败即停。若监控进程本身也被强杀，.exit 可能缺失。检查 journalctl -k、nvidia-smi 和实际进程状态，勿自动重启掩盖故障。

## 2026-12-20 原版完整基线复核

见 [BASELINE_AUDIT_20261220.md](BASELINE_AUDIT_20261220.md)。可运行 `bash sh/smoke_all_datasets.sh` 在真实 GPU 上逐个完成六入口短跑；支持 ISIC17_ROOT、ISIC18_ROOT、SMOKE_OUTPUT_ROOT、所有共用环境和数据路径覆盖。正常运行的默认 batch=8；作者默认=32。切勿将 smoke 指标用于论文。
