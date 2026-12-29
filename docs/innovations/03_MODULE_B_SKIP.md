# Hellinger通道质量重分配

研究动机：原路径为 同位置特征无条件相加；没有本机制的跨源匹配或差异校正。本机制的实际插入位置为：VSSM.forward_features_up 原相加处（上采样之前）；两个输入均 BHWC，按解码顺序 C=768/384/192。

基线尺度为 H×W×C，修正与被修正张量形状一致。浮点统计采用 FP32，恢复原布局和数据类型。校正强度一般为 g·tanh(θ)，θ 为初始 1 的逐通道参数；B/C 状态调节用逐通道强度均值广播至四方向、状态维度。数学定义以下列可执行张量公式为准，非伪代码。box=局部均值、high=x−box(x)、mag=通道绝对均值、axis=水平和垂直邻域均值、routes=四方向序列、lift=最近邻二倍展开。实际运算可追溯至 ops.py。梯度通过修正强度及输入特征传播；符号、min/max 等非光滑点遵循 PyTorch 的次梯度规则。

`models/vmunet/innovations/module_b.py`

```python
def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a = s.softmax(1); b = d.softmax(1)
        m = (a+b)/2
        # Hellinger barycenter with channel-mass redistribution
        delta = (4*(a*b).clamp_min(1e-12).sqrt()-4*m)*(s+d)*s.size(1)
        delta = delta.tanh()
        return decoder+skip+restore(self.scale()*delta,decoder)
```

独立消融：MODULE2_ENABLED=1，另外两项=0；默认全关；MODULE2_GAIN=0.1，可取 (0,1]；MODULE2_STAGES=1,2,3，合法层的非空子集。可对校正量、强度及梯度做可视化。检查误校正、极小特征尺度统计退化，比较去掉核心条件运算的等参控制。
