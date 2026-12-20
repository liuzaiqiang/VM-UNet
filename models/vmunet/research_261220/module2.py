import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module2(nn.Module):
    """方向曲率修正：分别评估水平和垂直二阶差分，沿较平滑方向做有限残差校正。输入输出维度不变。"""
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
        l,r,u,d=neighbors(x,self.window//2)
        h=(l+r)*0.5-x
        v=(u+d)*0.5-x
        eh,ev=rms(h),rms(v)
        weight=torch.sigmoid((ev-eh)/(ev+eh+1e-6)/self.temperature)
        delta=weight*h+(1-weight)*v
        return feature+(self.gain*torch.tanh(self.strength)*delta).to(feature.dtype)
