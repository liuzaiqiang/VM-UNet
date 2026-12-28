# 前景响应感知跳连（FRS）

前景响应感知跳连（FRS）。利用网络自身特征或预测的可学习响应选择可能具有目标信息的编码特征。 原路径为无条件同权相加，重复响应和互补响应使用相同系数。

**本实现的设计选择**　局部与全局响应超额量联合双源相关估计前景代理。

**位置与维度**　VSSM.forward_features_up 的加法处。decoder 和 skip 同为 BHWC，C 依次为 768、384、192。返回 d+s+校正量再进入 layer_up。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_b.py`

```python
def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        local = mag(s)-box(mag(s),5)
        regional = mag(d)-spatial(mag(d))
        response = self.foreground(torch.cat([local,regional,cos(s,d)],1)).float().sigmoid()
        delta = response*(s-box(d))-(1-response)*high(s)
        return decoder+skip+restore(self.scale()*delta,decoder)
```

**消融**　MODULE2_ENABLED=1，其余两个设 0。MODULE2_GAIN=0.1，范围 (0,1]。MODULE2_STAGES=1,2,3，零基、逗号分隔，可选非空子集。先对比 E2 和 E0，再比较 E7 与 E5。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
