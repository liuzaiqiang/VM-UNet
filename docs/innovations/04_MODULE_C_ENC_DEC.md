# 置信传播上采样

研究动机：原路径为 固定线性投影与空间重排；无本机制的尺度内容修正。本机制的实际插入位置为：Patch Expanding 后，解码 1–3 层 VSS 前，输出通道 384/192/96，source 是展开前特征。

基线尺度为 H×W×C，修正与被修正张量形状一致。浮点统计采用 FP32，恢复原布局和数据类型。校正强度一般为 g·tanh(θ)，θ 为初始 1 的逐通道参数；B/C 状态调节用逐通道强度均值广播至四方向、状态维度。数学定义以下列可执行张量公式为准，非伪代码。box=局部均值、high=x−box(x)、mag=通道绝对均值、axis=水平和垂直邻域均值、routes=四方向序列、lift=最近邻二倍展开。实际运算可追溯至 ops.py。梯度通过修正强度及输入特征传播；符号、min/max 等非光滑点遵循 PyTorch 的次梯度规则。

`models/vmunet/innovations/module_c.py`

```python
def forward(self, ref, source):
        x = layout(ref)
        p = layout(source).reshape(x.size(0),2,x.size(1),source.size(1),source.size(2)).mean(1)
        q = F.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
        # precision propagated from parent, use disagreement with bilinear estimate
        delta = (q-x)/(1+F.interpolate(box(high(p).square()),size=x.shape[-2:],mode='nearest'))
        return ref + restore(self.scale()*delta,ref)
```

独立消融：MODULE3_ENABLED=1，另外两项=0；默认全关；MODULE3_GAIN=0.1，可取 (0,1]；MODULE3_STAGES=1,2,3，合法层的非空子集。可对校正量、强度及梯度做可视化。检查误校正、极小特征尺度统计退化，比较去掉核心条件运算的等参控制。
