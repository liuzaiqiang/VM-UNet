# 论文与代码阶段性审计
原论文：https://arxiv.org/abs/2402.02491 ；正式 DOI 10.1145/3767748（ACM TOMM）。官方 https://github.com/JCruan519/VM-UNet。
目标基线 0086374c64938f464a6eb943fb440dfc698dceb1；只读 EMCAD 参考 commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885。
论文任务：Synapse、ISIC17、ISIC18；不扩展 ColonDB/ACDC。报告 Dice 81.08、89.03、89.71。
核心 VMUNet/VSSM 未改动。作者二分类 forward 自带 sigmoid，BCE+Dice；多分类返回 logits，CE+Dice；单通道 CT 在内部重复为 3 通道。
P0：原 Synapse H5 文件没有显式关闭；现使用上下文管理器。原仅测试入口引用未定义 epoch 且 DataParallel 键不一致，新入口严格加载裸模型 state_dict，旧入口仍保留。ISIC 作者 val/test 同集，新入口已恢复作者预划分 train/val 约7:3；实际作者压缩包尚未核实。
P1：Synapse 论文 T_max=50、作者代码100；新入口默认100、可覆盖。作者空 GT/非空预测 Dice=1 HD95=0，新入口忠实保留，同时不宣称它是统一公平指标。12病例 TopN 是监控性选择，会产生选择偏差；作者最低训练 loss best 保留，固定规则，不从 TopN 挑最终结果。
P2：原路径本地，改为公共路径；VMamba 权重文件夹名是新增约定。新增 Shell、日志、配置、运行目录、严格加载、last 开关。旧入口尚未全部迁移。
未获得正式论文全文、未逐层完整核验、无真实数据/GPU/权重、无完整验收。复杂度保留作者 THOP 函数，selective scan 自定义算子可能未统计。HD95 作者未传真实 spacing，不能宣称 mm。ISIC 新入口同时输出作者缩放空间全局指标及原始尺寸逐图指标。

后续补丁：新入口按作者同名及反向 decoder 层映射一次加载 checkpoint，报告匹配键、未匹配键、形状错误、实际参数覆盖率；严格加载失败即终止。Synapse 叠加图改用 EMCAD 同一 overlay_masks API/颜色集合及透明度；尚无真实图像做逐像素比对。TopN 全指标包括作者 Dice/HD95 与额外 IoU/ASSD（未定义值排除并记录计数）。
