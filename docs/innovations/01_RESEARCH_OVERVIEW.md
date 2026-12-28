# PSS-RCF-SPR · Relative Position Calibration VM-UNet
分支 `261228_3M_08_pss_rcf_spr`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合空间位置感知状态建模与亚像素重建校正的医学图像分割方法》

英文候选题目 “Relative Position Calibration in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
提高低对比度边界及亚像素级重建质量。建议先验证 ISIC 皮肤镜与 ColonDB 内镜，重点分析边界对比度。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|利用行列响应质量的累积分位数定义坐标，调制两轴曲率和交叉项|E1 对 E0|
|编码器的哪些响应应进入解码器？|中心与内窗均值共同作参照，外窗两路反差之差及夹角共同决定注入|E2 对 E0|
|尺度变化会丢失哪些结构？|分离全图相位偏置和局部相位，父层纹理决定去偏或增强|E3 对 E0|

## 判别实验
用平移与裁剪检查坐标敏感性，观察棋盘伪影。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
