# GSF-SNF-LFP · Gradient Guided Scanning VM-UNet
分支 `261228_3M_12_gsf_snf_lfp`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合梯度感知扫描融合与低频语义保持下采样的医学图像分割方法》

英文候选题目 “Gradient Guided Scanning in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
改善超声图像、低对比度组织及噪声背景下的分割表现。建议先验证 ISIC 皮肤镜与 ColonDB 内镜，重点分析边界对比度。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|轴向变化竞争正交扫描对，低方向性位置用正反差补偿|E1 对 E0|
|编码器的哪些响应应进入解码器？|只抑制超过局部噪声均值且解码端不支持的异常高频|E2 对 E0|
|尺度变化会丢失哪些结构？|压缩前低频与输出两组通道中心比较，按组间夹角分配漂移|E3 对 E0|

## 判别实验
受控添加噪声并保持同一标签，检查真实边界误抑制。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
