# DSS-ERD-MMT · Dual Timescale Memory VM-UNet
分支 `261228_3M_11_dss_erd_mmt`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合动态状态尺度选择与多阶段记忆传递的医学图像分割方法》

英文候选题目 “Dual Timescale Memory in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
在语义逐级恢复过程中避免边界与区域信息互相干扰。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|局部粗糙度占比驱动半通道相反方向的步长扰动|E1 对 E0|
|编码器的哪些响应应进入解码器？|把共同语义留给区域支路，边缘支路补入解码缺失部分|E2 对 E0|
|尺度变化会丢失哪些结构？|用父层两半通道均值作记忆，分歧作置信惩罚|E3 对 E0|

## 判别实验
对照边界带与区域内 Dice，排查两组记忆塌缩。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
