# SRC-ARF-SCC · Scale Cycle Correction VM-UNet
分支 `261228_3M_20_src_arf_scc`，独立基线 [all_dataset_support](https://github.com/liuzaiqiang/VM-UNet/tree/06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c)。

中文候选题目《融合空间状态残差自校正与尺度转换一致性的医学图像分割方法》

英文候选题目 “Scale Cycle Correction in Visual State Space Networks for Medical Image Segmentation”

## 待证假设
降低多阶段信息传递中的累积误差。建议先验证 Synapse CT，重点按器官大小和形态分组。把序列建模、跨层传递和尺度变换视作三个独立干预点。训练时不使用额外标注信息，观察下述每项能否单独解释增益。

|问题|潜在贡献|单项实验|
|---|---|---|
|扫描状态如何保留空间线索？|分离状态与局部响应误差的慢变项和细节项，交叉调节|E1 对 E0|
|编码器的哪些响应应进入解码器？|跨路幅度差和方向互补程度分别驱动全带与高频残差|E2 对 E0|
|尺度变化会丢失哪些结构？|复用同尺度编码压缩层重编码，误差经线性权重转置和原相位逆排列回传，不假定归一化可逆|E3 对 E0|

## 判别实验
比较重编码误差与真实分割误差，排查共享权重的梯度冲突。比较 E7 与 E4、E5、E6，确认单独有效的机制合用后仍有收益。用相同输入、GT、预测、FP/FN 和局部放大图，既报告典型改善也报告失败病例。若仅单种子获益或只在按测试集选权重时有效，降低贡献表述。实验命令见 [06](06_EXPERIMENT_COMMANDS.md)。
