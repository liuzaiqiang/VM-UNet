# 输入条件化状态参数调节（CSP）

输入条件化状态参数调节（CSP）。在保持状态参数稳定约束的前提下，根据输入特征调节可控的状态更新参数。 原路径为局部深度卷积、四向状态扫描、求和与门控，方向间没有单独的显式质量判断。

**本实现的设计选择**　用样本内偏差标准化后的异常度、局部相似性和通道中心共同调制步长。

**位置与维度**　步长投影后、原始偏置与 softplus 前。修正按行、列及其逆序重排，形状 B×4×2C×HW，保持 A 为负、D 直通和原 FP32 扫描。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_a.py`

```python
def forward(self, x, dts):
        x = x.float()
        center = spatial(x)
        scale = spatial((x-center).abs())
        surprise = (x-center)/(scale+1e-4)
        delta = surprise.tanh()*cos(x,box(x))-center.tanh()*mag(high(x)).tanh()
        row = delta.flatten(2)
        col = delta.transpose(2,3).flatten(2)
        routes = torch.stack((row,col),1)
        ordered = torch.cat((routes,routes.flip(-1)),1)
        return dts.float()+self.scale().transpose(1,2)*ordered.tanh()
```

**消融**　MODULE1_ENABLED=1，其余两个设 0。MODULE1_GAIN=0.1，范围 (0,1]。MODULE1_STAGES=0,1,2,3，零基、逗号分隔，可选非空子集。先对比 E1 和 E0，再比较 E7 与 E6。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
