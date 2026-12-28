# LTC-MSF-SAC · Morphological Continuity VM-UNet
分支 `261228_3M_16_ltc_msf_sac`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合局部拓扑连续性增强与尺度自适应压缩的医学图像分割方法》

英文候选题目 “Morphological Continuity in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
缓解细小目标断裂和空间信息过度压缩。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|检验两端一致但中心不一致的邻接缺口再补偿|E1 对 E0|
|编码器的哪些响应应进入解码器？|由局部上下包络确定有符号形态位置，按语义相关性注入|E2 对 E0|
|尺度变化会丢失哪些结构？|块内复杂度相对上下文的偏差控制最大池化与平均池化折中|E3 对 E0|

## 判别实验
统计断裂与连通分量，不能据此宣称严格拓扑保证。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
