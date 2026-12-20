# 核验相关工作（摘要级，非穷尽查新）
1. Jiacheng Ruan, Jincheng Li, Suncheng Xiang, VM-UNet: Vision Mamba UNet for Medical Image Segmentation, 2024, arXiv:2402.02491, https://arxiv.org/abs/2402.02491 ; https://github.com/JCruan519/VM-UNet 。VSS 长程扫描与相加跳连；本研究不改变扫描。
2. VM-UNET-V2 Rethinking Vision Mamba UNet for Medical Image Segmentation, 2024, arXiv:2403.09157 https://arxiv.org/abs/2403.09157 。最相关方向：跨阶段融合；具体作者与代码及全文逐式对照待查，不把预印本当作已核验高水平会议。
3. Jun Ma, Feifei Li, Bo Wang, U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation, 2024, https://arxiv.org/abs/2401.04722 ; https://wanglab.ai/u-mamba.html 。CNN/SSM 混合局部/全局建模；本研究集中于相加跳连与最终重排后残差。
4. Kirillov et al., PointRend: Image Segmentation As Rendering, CVPR 2020, https://openaccess.thecvf.com/content_CVPR_2020/papers/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.pdf 。不确定点选择和迭代细分；本研究不采样点、不复制 PointRend。
5. Kervadec et al., Boundary loss for highly unbalanced segmentation, MIDL 2019, https://proceedings.mlr.press/v102/kervadec19a.html 。区域 loss 对不平衡任务的限制；本研究不改 loss。
6. Takikawa, Acuna, Jampani, Fidler, Gated-SCNN: Gated Shape CNNs for Semantic Segmentation, ICCV 2019, https://openaccess.thecvf.com/content_ICCV_2019/papers/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.pdf 。独立 shape stream 与 gate；本研究不新建 shape stream 或轮廓 loss。
7. Multi-Scale Channel Attention with Adaptive Frequency Decoupling for Medical Image Segmentation, BIBM 2025, DOI 10.1109/BIBM66473.2025.11357235, https://ieeexplore.ieee.org/abstract/document/11357235 。频率分解与小波边界模块；本设计使用局部均值频带/相位统计而非其三模块框架。作者与官方仓库待核实。
8. NexMamba: Nexus-driven multi-domain Mamba network for medical image segmentation, Biomedical Signal Processing and Control 122 (2026), DOI 10.1016/j.bspc.2026.110385 https://www.sciencedirect.com/science/article/pii/S1746809426009390 。图结构融合及频域细节；本设计不建图，也不声称上述机制无重叠。
以上是可访问索引/摘要及基线项目信息，不是完整逐代码比较；20%没有公认度量，不能以此证明新颖性。正式写作前必须逐机制查新、核验作者/venue/官方实现、引用并对照。
