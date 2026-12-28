# LGB-FRS-SPD · Foreground Preserving Compression VM-UNet
分支 `261228_3M_18_lgb_frs_spd`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合局部全局动态平衡与空间信息保持下采样的医学图像分割方法》

英文候选题目 “Foreground Preserving Compression in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
降低小病灶及少数类别目标的漏分割风险。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|局部复杂度决定局部与状态高频的消长，复杂度突变补充全局项|E1 对 E0|
|编码器的哪些响应应进入解码器？|局部与全局响应超额量联合双源相关估计前景代理|E2 对 E0|
|尺度变化会丢失哪些结构？|压缩前对四相位成对作差并加入交错对角项，保留块均值|E3 对 E0|

## 判别实验
小病灶召回和背景假阳性并列报告，响应图不代表概率。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
