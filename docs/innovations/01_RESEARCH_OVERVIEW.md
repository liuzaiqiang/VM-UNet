# DCR-CSM-SPE · Directional Decorrelation VM-UNet
分支 `261228_3M_10_dcr_csm_spe`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合方向相关性建模与结构保持型PatchExpanding的医学图像分割方法》

英文候选题目 “Directional Decorrelation in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
提升跨方向、跨通道及跨尺度的特征表示一致性。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|每路对其余三路之和计算冗余，按中心化冗余调整局部细节|E1 对 E0|
|编码器的哪些响应应进入解码器？|交换半通道的得分由跨层成对协方差决定，并用空间一致性抑制误换|E2 对 E0|
|尺度变化会丢失哪些结构？|轴向连续性加权后按上层纹理选择性去除低频偏移|E3 对 E0|

## 判别实验
比较方向相关矩阵和通道交换率，排查通道次序依赖。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
