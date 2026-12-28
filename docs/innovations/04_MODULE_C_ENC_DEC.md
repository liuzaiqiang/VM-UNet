# 编码阶段知识传递（EKT）

编码阶段知识传递（EKT）。将前一编码阶段的压缩结构摘要传递到下一阶段，形成显式信息保留路径。 原路径为固定学习到的线性投影和空间重排，缺少单独的内容校正环节。

**本实现的设计选择**　前级压缩的绝对高频与结构偏差分路传给下一级，没有教师或蒸馏损失。

**位置与维度**　Patch Merging 后，C=192、384、768，source 为合并前的特征。这里 H、W 指本阶段的空间尺寸。返回形状与被修正量相同。线性层和卷积沿用 PyTorch 初始化。

**计算式**　以基线量 T 为参照，输出 T + g·tanh(θ)⊙Δ，θ 是初值为 1 的逐通道参数。下方代码给出 Δ 的具体定义，所有可学习路径参加反向传播。layout/restore 做 BHWC 与 BCHW 转换，box 为不计填充的局部均值，high 为原值减 3×3 均值，mag 是通道绝对值均值，cos 沿通道计算，phase 去除 2×2 块均值，lift 为最近邻两倍上采样。仅使用代码列出的算子。

`models/vmunet/innovations/module_c.py`

```python
def forward(self, ref, source):
        x = layout(ref)
        parent = layout(source)
        summary = pool(high(parent).abs())
        structure = pool(parent)-box(pool(parent))
        a,b = x.chunk(2,1)
        delta = torch.cat([summary.tanh()*structure,structure*cos(structure,b-a)],1)
        return ref + restore(self.scale()*delta,ref)
```

**消融**　MODULE3_ENABLED=1，其余两个设 0。MODULE3_GAIN=0.1，范围 (0,1]。MODULE3_STAGES=0,1,2，零基、逗号分隔，可选非空子集。先对比 E3 和 E0，再比较 E7 与 E4。增益可比较 0.05、0.1、0.2。检查增益和输入梯度是否饱和。
