# WRE-IBF-MGR · Shared Weak Response Recovery VM-UNet
分支 `261228_3M_19_wre_ibf_mgr`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合弱响应区域状态增强与多粒度共享重建的医学图像分割方法》

英文候选题目 “Shared Weak Response Recovery in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
改善低显著性病灶分割与轻量化效率。建议先验证 ISIC 皮肤镜与 ColonDB 内镜，重点分析边界对比度。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|局部相对弱响应必须同时有两路上下文方向支持才补偿|E1 对 E0|
|编码器的哪些响应应进入解码器？|将语义差压至八分之一维，以重建码偏向哪一路决定注入与去噪|E2 对 E0|
|尺度变化会丢失哪些结构？|三阶段共享频带路由卷积，保留独立通道增益|E3 对 E0|

## 判别实验
比较共享与非共享参数预算，排查弱背景同时增强。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
