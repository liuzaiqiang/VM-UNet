# 跨尺度空间对齐（SSA）

跨尺度空间对齐（SSA）。根据编码和解码特征预测有界空间偏移，实现融合前的局部位置对齐。 原路径为无条件同权相加，重复响应和互补响应使用相同系数。

**本实现的设计选择**　从差异、相似度与解码边缘预测去局部均值的二维位移，单轴不超过一格。

**位置与维度**　VSSM.forward_features_up 的加法处。decoder 和 skip 同为 BHWC，C 依次为 768、384、192。返回 d+s+校正量再进入 layer_up。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_b.py`

```python
def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        h,w = s.shape[-2:]
        flow = self.flow(torch.cat([mag(s-d),cos(s,d),mag(high(d))],1)).float().tanh()
        flow = (flow-box(flow))*.5*(1-cos(s,d).relu())
        u,v = torch.meshgrid(torch.arange(h,device=s.device),torch.arange(w,device=s.device),indexing='ij')
        grid = torch.stack([(2*v+1+2*flow[:,0])/w-1,(2*u+1+2*flow[:,1])/h-1],-1)
        aligned = F.grid_sample(s,grid,padding_mode='border',align_corners=False)
        delta = aligned-s
        return decoder+skip+restore(self.scale()*delta,decoder)
```

**消融**　MODULE2_ENABLED=1，其余两个设 0。MODULE2_GAIN=0.1，范围 (0,1]。MODULE2_STAGES=1,2,3，零基、逗号分隔，可选非空子集。先对比 E2 和 E0，再比较 E7 与 E5。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
