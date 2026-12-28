# HFC-SSA-APM · Aligned Detail Preservation VM-UNet
分支 `261228_3M_05_hfc_ssa_apm`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合高频残差补偿与自适应PatchMerging的医学图像分割方法》

英文候选题目 “Aligned Detail Preservation in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
缓解编码过程中的空间错位与细小组织丢失。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|以跨窗口细节持续性增强高频并抑制局部能量异常|E1 对 E0|
|编码器的哪些响应应进入解码器？|从差异、相似度与解码边缘预测去局部均值的二维位移，单轴不超过一格|E2 对 E0|
|尺度变化会丢失哪些结构？|块内相对显著性乘子分解为零均值残差和饱和均值|E3 对 E0|

## 判别实验
绘制采样位移与器官边缘，检查网格采样非确定性。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
