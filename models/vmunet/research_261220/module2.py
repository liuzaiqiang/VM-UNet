import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module2(nn.Module):
    """边界约束扩散：按邻边归一化差异进行保边扩散，抑制孤立噪声。输入输出维度不变。"""
    def __init__(self, channels, gain=0.1, window=3, temperature=1.0):
        super().__init__()
        if channels < 1 or not 0 < gain <= 1 or window not in (3,5,7) or not 0.05 <= temperature <= 10:
            raise ValueError("Invalid research module configuration")
        self.channels, self.window, self.temperature = channels, window, temperature
        # 有界通道残差强度；初始化为 gain*tanh(1)，避免新增路径梯度为零。
        self.gain = gain
        self.strength = nn.Parameter(torch.ones(1,channels,1,1))

    def forward(self, feature):
        validate(feature,self.channels)
        x=feature.float()
        ns=neighbors(x,self.window//2)
        diffs=[v-x for v in ns]
        weights=[torch.exp(-rms(v)/(rms(x)+1e-6)/self.temperature) for v in diffs]
        delta=sum(w*v for w,v in zip(weights,diffs))/(1+sum(weights))
        return feature+(self.gain*torch.tanh(self.strength)*delta).to(feature.dtype)
