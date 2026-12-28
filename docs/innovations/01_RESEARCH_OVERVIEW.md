# SAN-DRC-GAR · Anisotropic Reconstruction VM-UNet
分支 `261228_3M_13_san_drc_gar`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合空间各向异性建模与几何自适应重建的医学图像分割方法》

英文候选题目 “Anisotropic Reconstruction in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
提高细长、弯曲及各向异性组织的分割能力。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|两轴导通差乘曲率差，导通场的高频另行调制局部响应|E1 对 E0|
|编码器的哪些响应应进入解码器？|双路置信差驱动竞争，同时用较弱置信约束共同高频|E2 对 E0|
|尺度变化会丢失哪些结构？|父层轴向能量与当前方向差联合决定重建方向，限制在块内|E3 对 E0|

## 判别实验
旋转输入后反变换预测，排查轴向偏置。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
