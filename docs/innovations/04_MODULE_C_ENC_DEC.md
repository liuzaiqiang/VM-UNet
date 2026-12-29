# 重排中心偏差压缩

研究动机：原路径为 固定线性投影与空间重排；无本机制的尺度内容修正。本机制的实际插入位置为：Patch Merging 后，0–2 编码层，输出通道 192/384/768，source 是合并前的特征。

基线尺度为 H×W×C，修正与被修正张量形状一致。浮点统计采用 FP32，恢复原布局和数据类型。校正强度一般为 g·tanh(θ)，θ 为初始 1 的逐通道参数；B/C 状态调节用逐通道强度均值广播至四方向、状态维度。数学定义以下列可执行张量公式为准，非伪代码。box=局部均值、high=x−box(x)、mag=通道绝对均值、axis=水平和垂直邻域均值、routes=四方向序列、lift=最近邻二倍展开。实际运算可追溯至 ops.py。梯度通过修正强度及输入特征传播；符号、min/max 等非光滑点遵循 PyTorch 的次梯度规则。

`models/vmunet/innovations/module_c.py`

```python
def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        m=(a+b+c+d)/4
        ext = torch.maximum(torch.maximum(a,b),torch.maximum(c,d))
        low = torch.minimum(torch.minimum(a,b),torch.minimum(c,d))
        delta=torch.cat([ext-m,low-m],1)
        return ref + restore(self.scale()*delta,ref)
```

独立消融：MODULE3_ENABLED=1，另外两项=0；默认全关；MODULE3_GAIN=0.1，可取 (0,1]；MODULE3_STAGES=0,1,2，合法层的非空子集。可对校正量、强度及梯度做可视化。检查误校正、极小特征尺度统计退化，比较去掉核心条件运算的等参控制。
