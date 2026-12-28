# 多频带状态空间交互（FSI）

多频带状态空间交互（FSI）。将不同频率成分作为状态建模的互补信息，通过轻量交互后进行扫描处理。 原路径为局部深度卷积、四向状态扫描、求和与门控，方向间没有单独的显式质量判断。

**本实现的设计选择**　低、中、高三带互相以余弦和幅值差调制后再扫描。

**位置与维度**　深度卷积激活后、序列化前，B×2C×H×W。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_a.py`

```python
def forward(self, x):
        ref = x
        x = x.float()
        low = box(x,5)
        mid = box(x)-low
        hi = high(x)
        delta = hi*cos(low,mid)+mid*cos(hi,mid)-low*mag(hi-mid).tanh()
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
```

**消融**　MODULE1_ENABLED=1，其余两个设 0。MODULE1_GAIN=0.1，范围 (0,1]。MODULE1_STAGES=0,1,2,3，零基、逗号分隔，可选非空子集。先对比 E1 和 E0，再比较 E7 与 E6。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
