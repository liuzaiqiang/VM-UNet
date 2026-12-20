import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module2(nn.Module):
    """相位偏差校正：以四倍PatchExpand的相位统计估计周期性偏差，局部平坦区抑制相位残差。输入输出维度不变。"""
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
        b,c,h,w=x.shape
        if h%4 or w%4:
            raise ValueError("Final PatchExpand must produce multiples of four")
        phase=x.reshape(b,c,h//4,4,w//4,4)
        bias=phase.mean((2,4),keepdim=True)-phase.mean((2,3,4,5),keepdim=True)
        bias=bias.expand_as(phase).reshape_as(x)
        variation=rms(x-mean(x,self.window))/(rms(x)+1e-6)
        delta=-bias*torch.exp(-variation/self.temperature)
        return feature+(self.gain*torch.tanh(self.strength)*delta).to(feature.dtype)
