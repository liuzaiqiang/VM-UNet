# FSI-FCS-CRR · Band Coupled Reconstruction VM-UNet
分支 `261228_3M_15_fsi_fcs_crr`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合多频带状态空间交互与跨分辨率残差重建的医学图像分割方法》

英文候选题目 “Band Coupled Reconstruction in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
实现区域语义和高频边界信息的协同恢复。建议先验证 ISIC 皮肤镜与 ColonDB 内镜，重点分析边界对比度。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|低、中、高三带互相以余弦和幅值差调制后再扫描|E1 对 E0|
|编码器的哪些响应应进入解码器？|高低频跨层一致度之差引导细节，两路低频差只在高频不一致处增强|E2 对 E0|
|尺度变化会丢失哪些结构？|比较父层组均值与子层回池化结果，用方向相似度修正并回补相位|E3 对 E0|

## 判别实验
按频带画误差，排查伪纹理增强。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
