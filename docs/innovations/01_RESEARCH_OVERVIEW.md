# MRS-BCC-FUR · Grouped Context Reconstruction VM-UNet
分支 `261228_3M_04_mrs_bcc_fur`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合多感受野状态空间建模与频域引导重建的医学图像分割方法》

英文候选题目 “Grouped Context Reconstruction in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
提升小目标与大目标同时存在时的分割稳定性。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|半通道分别取高通与大窗平滑，双向加减同一交互项|E1 对 E0|
|编码器的哪些响应应进入解码器？|两条反向局部匹配分别比较中心与两轴，按校正方向相似度重分权重|E2 对 E0|
|尺度变化会丢失哪些结构？|用块直流和交流分解配合父层高频导引，不使用全局 FFT|E3 对 E0|

## 判别实验
比较大小器官的边界误差，排查双向匹配互相抵消。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
