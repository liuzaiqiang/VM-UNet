# 扫描折返点抑制

研究动机：原路径为 局部卷积、四向扫描、同权求和与门控；缺少本机制所定义的条件调节。本机制的实际插入位置为：原始步长投影之后、加偏置与 softplus 之前；步长 B×4×2C×HW；行、列、逆行、逆列重排。

基线尺度为 H×W×C，修正与被修正张量形状一致。浮点统计采用 FP32，恢复原布局和数据类型。校正强度一般为 g·tanh(θ)，θ 为初始 1 的逐通道参数；B/C 状态调节用逐通道强度均值广播至四方向、状态维度。数学定义以下列可执行张量公式为准，非伪代码。box=局部均值、high=x−box(x)、mag=通道绝对均值、axis=水平和垂直邻域均值、routes=四方向序列、lift=最近邻二倍展开。实际运算可追溯至 ops.py。梯度通过修正强度及输入特征传播；符号、min/max 等非光滑点遵循 PyTorch 的次梯度规则。

`models/vmunet/innovations/module_a.py`

```python
def forward(self, x, dts):
        x = x.float()
        h,w = x.shape[-2:]
        u = torch.linspace(-1,1,w,device=x.device)[None,None,None,:]
        v = torch.linspace(-1,1,h,device=x.device)[None,None,:,None]
        delta = (u.abs()-v.abs())*torch.tanh(x) + .25*(u*v)*x.tanh()
        return dts.float()+self.scale().transpose(1,2)*routes(delta).tanh()
```

独立消融：MODULE1_ENABLED=1，另外两项=0；默认全关；MODULE1_GAIN=0.1，可取 (0,1]；MODULE1_STAGES=0,1,2,3，合法层的非空子集。可对校正量、强度及梯度做可视化。检查误校正、极小特征尺度统计退化，比较去掉核心条件运算的等参控制。
