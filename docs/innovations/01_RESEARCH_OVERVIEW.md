# GSS-SRS-PRR · Complementary State Recovery VM-UNet
分支 `261228_3M_06_gss_srs_prr`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合分组状态空间建模与渐进式分辨率恢复的医学图像分割方法》

英文候选题目 “Complementary State Recovery in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
在控制模型复杂度的同时减少无效特征传递。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|组差和共同低频的相关性决定语义回填与组间交换|E1 对 E0|
|编码器的哪些响应应进入解码器？|只有高频一致的投影重合量被扣除，剩余高频按不一致程度回补|E2 对 E0|
|尺度变化会丢失哪些结构？|父层幅值控制平滑，再对更新后的子块残差进行一致性校正|E3 对 E0|

## 判别实验
监测重合量和假阴性，排查有用的共同语义被误删。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
