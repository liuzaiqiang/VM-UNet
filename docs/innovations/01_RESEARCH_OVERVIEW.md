# SMM-PRF-MDR · Local Memory Calibration VM-UNet
分支 `261228_3M_03_smm_prf_mdr`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合状态记忆调节与多尺度细节重建的医学图像分割方法》

英文候选题目 “Local Memory Calibration in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
改善不同大小目标的长距离建模及空间细节恢复。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|局部粗糙度偏差和上下文余弦共同修正 softplus 前的步长|E1 对 E0|
|编码器的哪些响应应进入解码器？|用邻域相似度和细节能量计算双路可靠性差，再加入分歧区高通|E2 对 E0|
|尺度变化会丢失哪些结构？|父层细节引导短带和中带竞争|E3 对 E0|

## 判别实验
按器官大小检查步长分布与漏检，排查背景支配。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
