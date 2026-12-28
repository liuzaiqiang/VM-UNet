# LCE-BSG-AAD · Continuity Preservation VM-UNet
分支 `261228_3M_02_lce_bsg_aad`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合局部空间连续性增强与抗混叠下采样的医学图像分割方法》

英文候选题目 “Continuity Preservation in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
缓解下采样和序列化导致的边界信息损失。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|比较两轴邻域是否同向，在邻域桥接与环带对比间切换|E1 对 E0|
|编码器的哪些响应应进入解码器？|轴向曲率相对局部能量与解码细节相似度共同筛选边界|E2 对 E0|
|尺度变化会丢失哪些结构？|用块内纹理和局部高频的持续性限制平滑量，保留一致的细节|E3 对 E0|

## 判别实验
检查边缘是否在连续两次压缩后消失，排查小器官过平滑。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
