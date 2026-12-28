# BSC-HRF-DRF · Bidirectional Bias Correction VM-UNet
分支 `261228_3M_09_bsc_hrf_drf`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合双向扫描差异补偿与动态感受野恢复的医学图像分割方法》

英文候选题目 “Bidirectional Bias Correction in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
减少长条状组织和复杂边界处的错误预测。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|同轴正反差与局部细节比较，跨轴差异决定两轴补偿比例|E1 对 E0|
|编码器的哪些响应应进入解码器？|用余弦分歧相对局部均值的正负分别处理困难区与平坦区|E2 对 E0|
|尺度变化会丢失哪些结构？|父层幅值和方向差异竞争选择轴向、小窗和大窗修正|E3 对 E0|

## 判别实验
分别比较长轴与短轴误差，避免将噪声视作难点。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
