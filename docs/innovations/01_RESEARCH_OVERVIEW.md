# DAF-SDC-DUR · Directional Reconstruction VM-UNet
分支 `261228_3M_01_daf_sdc_dur`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合方向自适应扫描融合与动态上采样重建的医学图像分割方法》

英文候选题目 “Directional Reconstruction in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
提高不规则目标及复杂边界区域的特征表达和空间重建质量。建议先验证 ISIC 皮肤镜与 ColonDB 内镜，重点分析边界对比度。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|输入与各方向余弦相似度经反向竞争和空间去均值后按四路归一化，保留四路和的尺度|E1 对 E0|
|编码器的哪些响应应进入解码器？|用逐通道投影拆分样本级偏差与像素偏差，分别作用于跳连高频和跨层残差|E2 对 E0|
|尺度变化会丢失哪些结构？|水平、垂直、子块残差三路按位置竞争，最后去掉块均值以限制低频漂移|E3 对 E0|

## 判别实验
沿不规则边界叠加四向权重与重建前后块均值，排查过锐化。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
