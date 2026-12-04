# 2026-12-04 阶段变更
新增 research_run.py、research_paths.py、research_topn.py、六个数据集启动脚本、共用入口、队列、安装脚本及榜单单元测试；修复 H5/NPZ 文件显式关闭；调整原配置数据/权重默认路径；保留原模型。ISIC 分割协议改变，指标不能直接与原论文比较；Synapse 增加可选监控排名。未做真实训练测试。

## last.pth 最后一轮保存修正
将 last.pth 保存移出 epoch 循环，放在正常完成所有训练轮次后、加载 best.pth 之前。SAVE_LAST=0 完全不生成，1 仅写一次；三个训练启动脚本显式设置并支持外部覆盖，共用启动器校验 0/1。保持 best.pth、TopN、网络和训练超参数不变。未进行 GPU 实机验证。

## Synapse 取消训练结束后的自动测试
仅在新科研入口 research_run.py 的训练收尾处，对 Synapse 打印本次 best.pth 的绝对路径并返回，不再加载 best.pth 或执行最终测试；独立测试入口保留。ISIC2017/2018 自动测试不变；训练期间评价、best/TopN/last 保存规则、网络及超参数不变。原作者旧入口 train_synapse.py 留作历史对照，不属于当前 Shell 启动流程。未进行 GPU 实机验证。

## Best/TopN 统一可选策略
SELECTION_METRIC=loss/dice 同时控制 Best 与 Synapse TopN；默认 loss 保持作者 Best 依据（因此开启 TopN 时默认排名由旧 Dice 改为 Loss）。Loss 升序、Dice 降序；Best 不受门槛限制；同分保留早轮次；非法数值不入榜。Dice 门槛 TOP_N_THRESHOLD 默认80%，Loss 上限 TOP_N_LOSS_THRESHOLD 默认不限制；互斥。Synapse loss 采用训练集平均 Loss、dice 采用 test_vol Dice；ISIC 使用独立验证集 loss/作者全局 Dice。记录选择来源、指标及方向；保留 last.pth 最后一次保存、Synapse 无自动最终测试。额外修复队列前台 PID 字面量错误及评价 CSV 列不一致。未做 GPU 验证。

## 每轮评价（不跳过 Epoch）
替代上一版本的周期性评价：新科研训练入口每轮无条件调用 evaluate 一次，不受 SELECTION_METRIC 或 TOP_N_ENABLED 影响；Synapse 每轮计算全指标，TopN 复用同一次结果；ISIC 每轮独立验证。每轮记录 validation_history.csv、run.log，config.json 明确评价间隔为1。保留原选择指标来源、last 保存及最终自动测试策略。原作者历史入口不改动。新增 AST 回归测试；GPU 实机验证未执行。

## ISIC 恢复作者协议（覆盖前述三划分历史记录）
ISIC17/18 新旧入口默认使用作者预划分目录，train/val 两集合，最终测试和独立 test 命令共用 val；移除 EMCAD manifest 依赖、不重新抽样。新增样本内容指纹、旧协议权重拒绝及纯 Python 测试。保留每轮验证、Loss/Dice 可选、last 单次保存、Synapse 全部既有机制。未取得作者压缩包及 GPU 实测。

## 跨服务器环境安装
新增 sh/env_config.sh、sh/_conda_env.sh 共用定位，命令行覆盖 > 文件配置 > 自动探测；不写死用户路径。原作者核心版本保留，补充兼容版本约束，自动选择官方精确 wheel（本地优先），保护已有环境，pip check 和合成 GPU 前反向验收。CPU-only 安装明确标记未验证 GPU；实际网络下载及 GPU 验收尚未执行。

## 无 Git 部署与环境修复
训练/验证/测试记录 Git commit 改为非强制：无 .git、Git 不可用、HEAD 未提交或命令超时均警告并记录 unknown，不中断运行；正常 clone/worktree 保留 commit。新增独立标准库回归测试。按服务器复现的 torchaudio+mamba_ssm 退出冲突，移除不必要的音频依赖安装、版本检查及导入，不自动卸载已有环境中的包。原模型、数据划分及训练策略不变。完整 GPU 实机验收仍需服务器执行。

## 完全移除运行时 Git 绑定
删除 Git 元数据读取辅助模块及其专用测试；训练、验证、测试不检查 .git，不调用 Git 命令，不写 git_commit 字段，不输出 Git 相关警告。保留已有 Git 管理文件供开发使用，不影响运行。其他模型及实验设置不变。

## Synapse 每轮 Dice-only 评价与耗时记录
参照 EMCAD 的两阶段评价：每个 epoch 在完整12病例上无条件计算 Dice，不计算 HD95/IoU/ASSD；仅 TopN 入榜候选额外执行完整评价，继续保存原有完整指标和榜单信息。两阶段分别输出开始/结束日志和 synapse_evaluation_timing.csv；常规 validation_history.csv 保留字段，未计算指标为空。候选第二次推理避免缓存全部体积；独立测试、ISIC、原模型及训练超参数均保持不变。GPU 和真实数据耗时仍需实测。

## TopN 权重文件名统一
Loss/Dice 两种排名均采用 epoch_XXX_dice_XX.XX_hd95_XX.XX.pth，使用实际完整评价结果，保留两位小数；排名和淘汰仍按原始精度，不改入榜条件、评价时机或其他训练逻辑。新增文件名回归测试。

## 运行中断诊断与评价内存加固
后台和队列均由轻量 Bash 监督进程等待真实 Python 子进程，并在训练日志与 .exit 文件记录退出状态；.pid 仍为 Python PID，另有 .supervisor.pid。启用 faulthandler；逐 batch 开始/结束日志记录 RSS、allocated/reserved，BATCH_LOG_INTERVAL 默认1，可设20降低日志密度。Synapse 逐切片累计三维混淆矩阵，保留作者 Dice 空掩膜口径；完整评价距离计算使用联合前景 ROI，保持原网格距离和空掩膜定义。记录病例级进度，释放不再需要的 batch/volume 引用。修正 Synapse Dice 阈值无条件覆盖外部值及 Loss 模式冲突。未改变模型、优化器、数据划分、TopN 排名、文件名与评价时机。真实 GPU 崩溃原因仍需服务器退出码及内核日志确认。
