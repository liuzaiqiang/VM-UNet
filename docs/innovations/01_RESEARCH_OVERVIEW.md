# SDE-SFS-EKT · Sparse State Transfer VM-UNet
分支 `261228_3M_14_sde_sfs_ekt`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合状态特征去相关增强与编码阶段知识传递的医学图像分割方法》

英文候选题目 “Sparse State Transfer in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
提高有效特征利用率，避免随网络加深出现信息冗余。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|对状态输出两半通道做中心化交叉回归，双向扣除有界预测量|E1 对 E0|
|编码器的哪些响应应进入解码器？|以各通道跨路平均差学习软阈值，并恢复选中区域的细节|E2 对 E0|
|尺度变化会丢失哪些结构？|前级压缩的绝对高频与结构偏差分路传给下一级，没有教师或蒸馏损失|E3 对 E0|

## 判别实验
记录稀疏比例和通道相关性，检查有效响应被过滤。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
