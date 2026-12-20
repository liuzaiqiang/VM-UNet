# VM-UNet 原版基线锁定与全部官方数据集验收（2026-12-20）

## 来源与范围

- 论文 arXiv v2（2024-11-08）：https://arxiv.org/html/2402.02491v2 ，§IV-A/B。
- 官方代码 https://github.com/JCruan519/VM-UNet/tree/b87827eb5a5faff00bd4b7b6505e56d3ca813ca2
- 审核起点 https://github.com/liuzaiqiang/VM-UNet/tree/108cb22aa2e61fa291770a2042af855d91cbea23
- 论文明确报告 ISIC17、ISIC18、Synapse 三个数据集；官方 README、config、dataset 和两个 train 入口均覆盖。不存在需要猜测实现的第四个官方实验数据集。utils 中 isic18_82 仅为归一化条件，不是官方独立数据集或完整运行入口。
- 论文划分 ISIC17 1500/650，ISIC18 1886/808；Synapse 18/12 病例（8前景器官）。ISIC 作者压缩包未实际取得，不能仅靠数量证明划分身份；代码记录数量核对和文件指纹。默认不将 EMCAD 的 target 三划分当作作者数据。
- 官方 README 与 config 的目录拼写不同，兼容 isic17/isic2017、isic18/isic2018 和 list_Synapse/lists_Synapse。仍优先原工程目录。

## 模型和复杂度

本次使用实际克隆的两仓库 Python AST 对比，忽略注释和行号，两个核心文件完整 AST 相等：
- models/vmunet/vmamba.py：VSS、SS2D、多方向扫描、PatchEmbed/Merge/Expand、相加跳连、初始化完整一致。
- models/vmunet/vmunet.py：封装、单通道复制、输出激活、预训练映射完整一致。
- utils.py：cal_params_flops、CeDiceLoss、BceDiceLoss、DiceLoss、ISIC Normalize/Resize/ToTensor/Flip/Rotation AST 相等。
- datasets/dataset.py：Synapse RandomGenerator 与 random_rot_flip/random_rotate AST 相等。
- 入口固定 encoder [2,2,2,2]、decoder [2,2,2,1]；输出 Synapse 9 类（含背景），ISIC 1 通道 sigmoid。
- 复杂度只调用原始 utils.cal_params_flops：THOP profile(model, inputs=(1×3×H×W,))；Total params 使用 sum(p.numel())。THOP 未必覆盖自定义 scan，不补算、不冒称总真实运算数；没有 GPU 实测值。
- 模型文件及 research_topn.py 本次不改一字，测试 test_baseline_integrity 锁定归一化源码 SHA256。后续创新分支若有意改变结构，需要明确更新自己的保护测试，而不是篡改本基线。

## 论文与仓库配置区别

| 项目 | 作者论文 | 作者代码 | 本工程默认 |
|---|---|---|---|
| Batch | 32 | 32 | 8（既有显存适配；BATCH_SIZE=32 可恢复） |
| Epoch | 300 | 300 | 300 |
| LR / eta_min | 0.001 / 0.00001 | 同左 | 同左 |
| T_max | 50 | ISIC=50，Synapse=100 | 跟原始代码 |
| 优化器 | AdamW | AdamW | AdamW |
| 输入尺寸 | ISIC 256 / Synapse 224 | 同左 | 同左 |
| Loss | BCE+Dice / CE+Dice | 同左 | 同左 |
| Best / TopN | 不等同本工程 | ISIC loss；Synapse training loss | ISIC loss；Synapse Dice（既有 TopN/Best 设置） |

Synapse 使用12个测试病例每轮监控，并按它们选择 Best/TopN 时，存在测试集选择偏差；不能把该结果声称为独立无偏泛化。保留原作者空掩膜 Dice/HD95 约定；距离未传真实 spacing，报告 grid 单位，不冒充 mm。ISIC 原论文按缩放网格全局混淆矩阵统计，另有原图逐样本指标，不能混用。本次补齐全局 sensitivity/specificity 输出（不影响选择指标）。

## 本次工程修复

1. CONDA_BASE 覆盖时 CONDA_ENV_PREFIX 随新 base/name 解析，显式 prefix 仍最高优先；CONDA_BASE= 可启用自动查找。
2. 三套训练、测试与顺序 seed queue 继续有效；添加 RUN_DIR 环境变量，FOREGROUND=1 可前台等待队列，所有默认参数继续支持覆盖。前台启动也会把 Python 日志写入 logs；后台仍有 PID 和退出状态。
3. PNG 维持文件名、颜色、DPI、透明度；PIL 使用上下文管理、Matplotlib clear/close，默认每25切片收集循环引用（PNG_GC_INTERVAL=0关闭）。
4. 训练测试的所有模型结构、TopN 排名、门槛、同分策略、入榜及淘汰、Best/Last 保持既有逻辑。
5. 增加真实 GPU 的六入口 smoke 脚本，独立 smoke 目录，默认使用预训练。只短跑一轮、一个训练 batch、一个测试样本/病例，验证梯度、更新、checkpoint 严格加载及评估输出。不会将 smoke 结果作为正式数据。

## 实际运行命令

在仓库根目录执行（路径自行替换；保持 author split）：

```bash
CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 \
ISIC17_ROOT=/data/isic/vmunet/ISIC2017 ISIC18_ROOT=/data/isic/vmunet/ISIC2018 \
DATA_ROOT=/data PRETRAINED_WEIGHT=/path/vmamba_small_e238_ema.pth \
bash sh/smoke_all_datasets.sh
```

或单独启动，例如：
```bash
CONDA_BASE=/your/conda CONDA_ENV_NAME=vmunet CUDA_VISIBLE_DEVICES=0 \
BATCH_SIZE=8 MAX_EPOCHS=300 BASE_LR=0.001 IMG_SIZE=224 T_MAX=100 \
TOP_N_ENABLED=1 TOP_N=5 TOP_N_THRESHOLD=80 BEST_DICE_THRESHOLD=75 \
bash sh/run_seed_queue.sh synapse 42 43 44
```

ISIC17/18 使用对应 dataset 名称、IMG_SIZE=256、T_MAX=50，移除 Synapse 专属 TopN 参数；ISIC_ROOT 可分别覆盖。
单次测试使用 CHECKPOINT=/path/*.pth 与该权重同目录 config.json，确保协议与模型配置可追溯。测试恢复训练结构和记录的超参；可显式覆盖数据路径、workers、GPU、PNG、输出位置，不使用测试命令改写训练分辨率。RUN_DIR 为已存在的空目录，不应在同一多种子队列里复用。
SAVE_PNG=0 关闭常规全切片 PNG，保留 NPZ 与 research_diagnostics 中小规模错误图；PNG_GC_INTERVAL 默认25。没有删去任何诊断输出。

## 验证边界

本地 bash -n、Python compileall、unittest 和 mock Python 壳层六入口/顺序队列/Conda 路径均可执行。当前环境没有 GPU、PyTorch、Mamba、真实数据和预训练权重；不能宣称完整训练、测试、实际 PNG 压力测试或指标复现已通过。实际 GPU 六入口 smoke 必须在用户服务器上运行；正式三数据集完整训练另行验收。
