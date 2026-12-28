# 动态感受野恢复（DRF）

动态感受野恢复（DRF）。在解码阶段根据输入内容选择不同局部上下文范围。 原路径为固定学习到的线性投影和空间重排，缺少单独的内容校正环节。

**本实现的设计选择**　父层幅值和方向差异竞争选择轴向、小窗和大窗修正。

**位置与维度**　Patch Expanding 后、当前阶段 VSS 前，C=384、192、96。上一级分辨率减半，通道数翻倍。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_c.py`

```python
def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        parent = lift(mag(layout(source)))
        logits = torch.cat([-mag(h-v),mag(high(x))-parent,parent-mag(x)],1)
        p,q,r = logits.softmax(1).chunk(3,1)
        delta = p*((h+v)/2-x)+q*(box(x)-x)+r*(box(x,7)-x)
        return ref + restore(self.scale()*delta,ref)
```

**消融**　MODULE3_ENABLED=1，其余两个设 0。MODULE3_GAIN=0.1，范围 (0,1]。MODULE3_STAGES=1,2,3，零基、逗号分隔，可选非空子集。先对比 E3 和 E0，再比较 E7 与 E4。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
