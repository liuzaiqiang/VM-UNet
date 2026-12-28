# LSG-CFE-MFD · Structure Gated Transfer VM-UNet
分支 `261228_3M_07_lsg_cfe_mfd`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合局部结构感知门控与多频率下采样的医学图像分割方法》

英文候选题目 “Structure Gated Transfer in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
改善不规则病灶与低对比度区域的特征表达。建议先验证 ISIC 皮肤镜与 ColonDB 内镜，重点分析边界对比度。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|局部纹理离群量乘门控预激活，同时叠加邻域一致的高频|E1 对 E0|
|编码器的哪些响应应进入解码器？|均值高频与半差相乘判别极性，差异的局部变化反向调节共同部分|E2 对 E0|
|尺度变化会丢失哪些结构？|块直流引导两轴差和对角残差分别回注|E3 对 E0|

## 判别实验
查看门控分布及伪边缘，排查纹理噪声放大。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
