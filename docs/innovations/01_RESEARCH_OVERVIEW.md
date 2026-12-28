# CSP-FDC-PSA · Distribution Conditioned Memory VM-UNet
分支 `261228_3M_17_csp_fdc_psa`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合输入条件化状态参数调节与渐进式语义聚合的医学图像分割方法》

英文候选题目 “Distribution Conditioned Memory in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
改善不同类型医学图像的特征分布适应能力。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|用样本内偏差标准化后的异常度、局部相似性和通道中心共同调制步长|E1 对 E0|
|编码器的哪些响应应进入解码器？|全图绝对偏差比受限于半倍至两倍，局部去中心一致性限制校准|E2 对 E0|
|尺度变化会丢失哪些结构？|先按父层两组局部相似度聚合，再以子层支持调节语义和细节|E3 对 E0|

## 判别实验
按成像来源统计通道分布漂移，避免把同域表现当跨域泛化。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
