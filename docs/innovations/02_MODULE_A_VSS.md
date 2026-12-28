# 方向相关性建模（DCR）

方向相关性建模（DCR）。根据四方向响应之间的相关程度进行冗余控制或互补信息增强。 原路径为局部深度卷积、四向状态扫描、求和与门控，方向间没有单独的显式质量判断。

**本实现的设计选择**　每路对其余三路之和计算冗余，按中心化冗余调整局部细节。

**位置与维度**　四路恢复相同坐标后、out_norm 前。每路 B×2C×HW，依次为行正逆和列正逆。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_a.py`

```python
def forward(self, x, ys):
        x = x.float()
        routes = [v.reshape_as(x) for v in ys]
        total = sum(routes)
        redundancy = [cos(t,total-t) for t in routes]
        center = sum(redundancy)/4
        delta = sum((center-r)*high(t) for t,r in zip(routes,redundancy))
        return (total+self.scale()*delta).flatten(2)
```

**消融**　MODULE1_ENABLED=1，其余两个设 0。MODULE1_GAIN=0.1，范围 (0,1]。MODULE1_STAGES=0,1,2,3，零基、逗号分隔，可选非空子集。先对比 E1 和 E0，再比较 E7 与 E6。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
