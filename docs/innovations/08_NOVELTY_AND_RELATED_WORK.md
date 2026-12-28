# 机制对照与新颖性风险

[VM-UNet，ACM TOMM，DOI 10.1145/3767748](https://doi.org/10.1145/3767748) 为对照。VMamba 的扫描、LocalMamba 的窗口、EMCAD 的分组注意力与多尺度解码、DySample 的采样和 FreqFusion 的频率处理是重点查重对象。下方区分提出的实现与已有方向。不能仅凭三个机制组合声称首创。

|位置|基线对照|本分支实质改动|
|---|---|---|
|A|原 SS2D 四方向扫描与直接累加|输入与各方向余弦相似度经反向竞争和空间去均值后按四路归一化，保留四路和的尺度|
|B|同位置直接相加|用逐通道投影拆分样本级偏差与像素偏差，分别作用于跳连高频和跨层残差|
|C|合并或展开后的固定重排路径|水平、垂直、子块残差三路按位置竞争，最后去掉块均值以限制低频漂移|

旧 261220 系列的 20 个组合复用了局部反差互补、邻域匹配迁移、双源一致支持、统计尺度校准、正交残差选择，以及边界约束扩散、方向曲率修正、双带竞争恢复、相位偏差校正。重点排查 04/05 的邻域对应、06 的正交分量、08 的相位、15 的频带、17 的统计量。旧方案以跳连与重建为主。本分支的 A 改动在 SS2D 内部，B 和 C 仍需逐项与同类模块做受控比较，不能把 A 的差异归给 B 或 C。

### 横向机制对照

|编号|A|B|C|
|---|---|---|---|
|01|输入与各方向余弦相似度经反向竞争和空间去均值后按四路归一化，保留四路和的尺度|用逐通道投影拆分样本级偏差与像素偏差，分别作用于跳连高频和跨层残差|水平、垂直、子块残差三路按位置竞争，最后去掉块均值以限制低频漂移|
|02|比较两轴邻域是否同向，在邻域桥接与环带对比间切换|轴向曲率相对局部能量与解码细节相似度共同筛选边界|用块内纹理和局部高频的持续性限制平滑量，保留一致的细节|
|03|局部粗糙度偏差和上下文余弦共同修正 softplus 前的步长|用邻域相似度和细节能量计算双路可靠性差，再加入分歧区高通|父层细节引导短带和中带竞争|
|04|半通道分别取高通与大窗平滑，双向加减同一交互项|两条反向局部匹配分别比较中心与两轴，按校正方向相似度重分权重|用块直流和交流分解配合父层高频导引，不使用全局 FFT|
|05|以跨窗口细节持续性增强高频并抑制局部能量异常|从差异、相似度与解码边缘预测去局部均值的二维位移，单轴不超过一格|块内相对显著性乘子分解为零均值残差和饱和均值|
|06|组差和共同低频的相关性决定语义回填与组间交换|只有高频一致的投影重合量被扣除，剩余高频按不一致程度回补|父层幅值控制平滑，再对更新后的子块残差进行一致性校正|
|07|局部纹理离群量乘门控预激活，同时叠加邻域一致的高频|均值高频与半差相乘判别极性，差异的局部变化反向调节共同部分|块直流引导两轴差和对角残差分别回注|
|08|利用行列响应质量的累积分位数定义坐标，调制两轴曲率和交叉项|中心与内窗均值共同作参照，外窗两路反差之差及夹角共同决定注入|分离全图相位偏置和局部相位，父层纹理决定去偏或增强|
|09|同轴正反差与局部细节比较，跨轴差异决定两轴补偿比例|用余弦分歧相对局部均值的正负分别处理困难区与平坦区|父层幅值和方向差异竞争选择轴向、小窗和大窗修正|
|10|每路对其余三路之和计算冗余，按中心化冗余调整局部细节|交换半通道的得分由跨层成对协方差决定，并用空间一致性抑制误换|轴向连续性加权后按上层纹理选择性去除低频偏移|
|11|局部粗糙度占比驱动半通道相反方向的步长扰动|把共同语义留给区域支路，边缘支路补入解码缺失部分|用父层两半通道均值作记忆，分歧作置信惩罚|
|12|轴向变化竞争正交扫描对，低方向性位置用正反差补偿|只抑制超过局部噪声均值且解码端不支持的异常高频|压缩前低频与输出两组通道中心比较，按组间夹角分配漂移|
|13|两轴导通差乘曲率差，导通场的高频另行调制局部响应|双路置信差驱动竞争，同时用较弱置信约束共同高频|父层轴向能量与当前方向差联合决定重建方向，限制在块内|
|14|对状态输出两半通道做中心化交叉回归，双向扣除有界预测量|以各通道跨路平均差学习软阈值，并恢复选中区域的细节|前级压缩的绝对高频与结构偏差分路传给下一级，没有教师或蒸馏损失|
|15|低、中、高三带互相以余弦和幅值差调制后再扫描|高低频跨层一致度之差引导细节，两路低频差只在高频不一致处增强|比较父层组均值与子层回池化结果，用方向相似度修正并回补相位|
|16|检验两端一致但中心不一致的邻接缺口再补偿|由局部上下包络确定有符号形态位置，按语义相关性注入|块内复杂度相对上下文的偏差控制最大池化与平均池化折中|
|17|用样本内偏差标准化后的异常度、局部相似性和通道中心共同调制步长|全图绝对偏差比受限于半倍至两倍，局部去中心一致性限制校准|先按父层两组局部相似度聚合，再以子层支持调节语义和细节|
|18|局部复杂度决定局部与状态高频的消长，复杂度突变补充全局项|局部与全局响应超额量联合双源相关估计前景代理|压缩前对四相位成对作差并加入交错对角项，保留块均值|
|19|局部相对弱响应必须同时有两路上下文方向支持才补偿|将语义差压至八分之一维，以重建码偏向哪一路决定注入与去噪|三阶段共享频带路由卷积，保留独立通道增益|
|20|分离状态与局部响应误差的慢变项和细节项，交叉调节|跨路幅度差和方向互补程度分别驱动全带与高频残差|复用同尺度编码压缩层重编码，误差经线性权重转置和原相位逆排列回传，不假定归一化可逆|

### 可证伪性与限制

沿不规则边界叠加四向权重与重建前后块均值，排查过锐化。对每个模块分别比较输入证据、变换算子、条件控制、融合规则和参数共享五项。若最近邻工作中至少一项存在可验证的核心差异，可记录该具体差异及去除它的实验。五项等权仅供内部复核，不能据此认证学术原创比例。未逐篇复现所有方法，不能证明对所有既有实现均有 20% 差异。专业审稿风险在于已知算子重新组合、近似公式同构或收益源于附加参数。需补等参对照和跨种子检验。

### 检索索引

以下为题录和摘要检索范围，含预印本，不将预印本年份当作正式发表年份。未核实的正式会刊和 DOI 留空。

- [VM-UNet: Vision Mamba UNet for Medical Image Segmentation](https://arxiv.org/abs/2402.02491)
- [VMamba: Visual State Space Model](https://arxiv.org/abs/2401.10166)
- [MHS-VM: Multi-Head Scanning in Parallel Subspaces for Vision Mamba](https://arxiv.org/abs/2406.05992)
- [Mamba-UNet: UNet-Like Pure Visual Mamba for Medical Image Segmentation](https://arxiv.org/abs/2402.05079)
- [EfficientVMamba: Atrous Selective Scan for Light Weight Visual Mamba](https://arxiv.org/abs/2403.09977)
- [LocalMamba: Visual State Space Model with Windowed Selective Scan](https://arxiv.org/abs/2403.09338)
- [MambaOut: Do We Really Need Mamba for Vision?](https://arxiv.org/abs/2405.07992)
- [MambaVision: A Hybrid Mamba-Transformer Vision Backbone](https://openaccess.thecvf.com/content/CVPR2025/papers/Hatamizadeh_MambaVision_A_Hybrid_Mamba-Transformer_Vision_Backbone_CVPR_2025_paper.pdf#page=1)
- [SegMamba: Long-range Sequential Modeling Mamba For 3D Medical Image Segmentation](https://arxiv.org/abs/2401.13560)
- [Swin-UMamba: Mamba-based UNet with ImageNet-based pretraining](https://arxiv.org/abs/2402.03302)
- [LKM-UNet: Large Kernel Vision Mamba UNet for Medical Image Segmentation](https://arxiv.org/abs/2403.07332)
- [EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation](https://arxiv.org/abs/2405.06880)
- [G-CASCADE: Efficient Cascaded Graph Convolutional Decoding for 2D Medical Image Segmentation](https://arxiv.org/abs/2310.16175)
- [Multi-scale Hierarchical Vision Transformer with Cascaded Attention Decoding for Medical Image Segmentation](https://arxiv.org/abs/2303.16892)
- [Learning to Upsample by Learning to Sample](https://arxiv.org/abs/2308.15085)
- [SAPA: Similarity-Aware Point Affiliation for Feature Upsampling](https://arxiv.org/abs/2209.12866)
- [On Point Affiliation in Feature Upsampling](https://arxiv.org/abs/2307.08198)
- [Frequency-aware Feature Fusion for Dense Image Prediction](https://arxiv.org/abs/2408.12879)
- [Wavelet Convolutions for Large Receptive Fields](https://arxiv.org/abs/2407.05848)
- [VM-UNET-V2 Rethinking Vision Mamba UNet for Medical Image Segmentation](https://arxiv.org/abs/2403.09157)
- [MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation](https://arxiv.org/abs/2303.09975)
- [ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders](https://arxiv.org/abs/2301.00808)
- [Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images](https://arxiv.org/abs/2201.01266)
- [nnFormer: Interleaved Transformer for Volumetric Segmentation](https://arxiv.org/abs/2109.03201)
- [U-RWKV: Lightweight medical image segmentation with direction-adaptive RWKV](https://arxiv.org/abs/2507.11415)
- [ProSMA-UNet: Decoder Conditioning for Proximal-Sparse Skip Feature Selection](https://arxiv.org/abs/2603.03187)
- [RWKV-UNet: Improving UNet with Long-Range Cooperation for Effective Medical Image Segmentation](https://arxiv.org/abs/2501.08458)
- [Med-URWKV: Pure RWKV With ImageNet Pre-training For Medical Image Segmentation](https://arxiv.org/abs/2506.10858)
- [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)
- [MSA$^2$Net: Multi-scale Adaptive Attention-guided Network for Medical Image Segmentation](https://arxiv.org/abs/2407.21640)
- [TransGUNet: Transformer Meets Graph-based Skip Connection for Medical Image Segmentation](https://arxiv.org/abs/2502.09931)
- [MACMD: Multi-dilated Contextual Attention and Channel Mixer Decoding for Medical Image Segmentation](https://arxiv.org/abs/2511.05803)
- [SMAFormer: Synergistic Multi-Attention Transformer for Medical Image Segmentation](https://arxiv.org/abs/2409.00346)
