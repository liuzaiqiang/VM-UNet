# 创新性查重
正式基线：[VM-UNet, ACM TOMM](https://doi.org/10.1145/3767748)。A 与已有方向的区别：LocalMamba / EfficientVMamba：不改变窗口和扫描路径；在原卷积激活后对扫描输入做确定性结构变换。 B 对照 G-CASCADE、TransGUNet 的图/跨层融合以及旧跳连各类残差校正，不加入额外图网络而按本分支 module_b.py 计算。C 对照 DySample、SAPA、FreqFusion：保留原投影与重排，不预测独立采样偏移，按 module_c.py 的条件修正。真正计算区别以 02–04 的逐式代码为依据，不把插入位置或改名当成核心差异。

旧 261220 系列和 261228 系列包含方向融合、频带、局部一致性、边界扩散、通道统计与尺度纠偏。本次使用以下具体定义区分；同类算子仍有同构风险，尤其是频域、图扩散、置信门控。逐项看证据来源、核心变换、条件控制、更新规则、共享方式；这五项是内部复核框架，不是学术原创百分比的客观标准。未逐篇复现，不宣称已经证明 20% 原创差异。建议做等参对照，特别检验实际核心公式去除后的结果。未有真实增益不作涨点保证。

|本轮编号|A|B|C|
|---:|---|---|---|
|1|四向稳健似然校正|逆方差精度融合|置信传播上采样|
|2|符号边缘步长|有符号图消息|方向导通插值|
|3|状态写入-读取反比调节|三角共识融合|二次曲率校正|
|4|状态注入相位旋转|局部中位差滤波|Haar符号细节保持|
|5|扫描折返点抑制|解码相对熵|像素块接缝修复|
|6|状态读出饱和抑制|Hellinger通道质量重分配|多相梯度重建|
|7|守恒通量扫描输入|原型字典投影|矩匹配压缩|
|8|状态尾部峰度控制|Jensen-Shannon分歧|子像素条件插值|
|9|混合偏导状态输入|局部回归残差融合|Laplacian金字塔重建|
|10|双分支门控能量校准|Kalman式新息|容积守恒展开|
|11|路径截尾中心|双源T分布融合|保边双线性锐化|
|12|状态输入局部偏度|指数证据冲突|多相反差压缩|
|13|有界序列跳变复位|概率质量迁移|反向样条差补偿|
|14|状态门控相关性代理|局部方差混合|重排中心偏差压缩|
|15|路径乘积符号共识|双源通道循环关联|多相凸重组|
|16|状态输入软符号对比|通道几何均值|粗尺度秩约束投影|
|17|方向序列漂移补偿|双域频谱相位校正|局部梯度协方差|
|18|扫描输入累积基线移除|Huber新息滤波|混合差分下采样|
|19|状态写入能量约束|残差邻域传播|双边图上采样|
|20|门控通道集中度|局部符号直方图|对角压缩校准|
|21|四向逆幅度置信|逐通道累积质量差|子块方差恢复|
|22|扫描输入频谱阈控|频率竞争混合|频谱受限重建|
|23|状态写入软阈值|局部岭回归传递|子位置符号保留|
|24|扫描输入极值包络|梯度符号一致选择|分辨率残差斜坡|
|25|门控矩比校正|差值总变差近端|通道分组重建|
|26|方向重构误差|解码K近邻代理|极值差分扩展|
|27|状态步长局部边界梯度|局部互信息代理|邻域子像素平滑|
|28|状态输入组能量均衡|双源分位数中心|压缩后对比矩输运|
|29|状态读取跨方向均衡|局部Cauchy相似|多相自适应幅度|
|30|状态写读反向上下文|双源散度向量|压缩软最大与软最小|

## 题录/摘要检索索引
以下包括预印本，不将其年份冒称正式发表年份；未核实 DOI 不编造。部分较早文献为背景。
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

- [UM-Mamba, Computer Vision and Image Understanding, spiral selective scan](https://doi.org/10.1016/j.cviu.2025.104436)
- [EFFM, Biomedical Signal Processing and Control](https://doi.org/10.1016/j.bspc.2025.109334)
- [SGA-TransUNet, Digital Signal Processing](https://doi.org/10.1016/j.dsp.2026.106391)
- [DEC-UNet, Computers in Biology and Medicine](https://doi.org/10.1016/j.compbiomed.2026.111802)
- [ASRDNet, Neurocomputing](https://doi.org/10.1016/j.neucom.2025.130434)
- [UFU-Net](https://doi.org/10.1049/cit2.70193)
