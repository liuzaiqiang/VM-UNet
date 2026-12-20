import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module1(nn.Module):
    """正交残差选择：消除与解码器重复的跳连分量；局部正交残差的能量决定补偿。输入输出维度不变。"""
    def __init__(self, channels, gain=0.1, window=3, temperature=1.0):
        super().__init__()
        if channels < 1 or not 0 < gain <= 1 or window not in (3,5,7) or not 0.05 <= temperature <= 10:
            raise ValueError("Invalid research module configuration")
        self.channels, self.window, self.temperature = channels, window, temperature
        # 有界通道残差强度；初始化为 gain*tanh(1)，避免新增路径梯度为零。
        self.gain = gain
        self.strength = nn.Parameter(torch.ones(1,channels,1,1))

    def forward(self, decoder, skip):
        # 原始跳连：BHWC；没有插值或补零对齐。
        if decoder.shape != skip.shape:
            raise ValueError("Decoder and skip must have identical BHWC shape")
        d=decoder.permute(0,3,1,2).float()
        s=skip.permute(0,3,1,2).float()
        validate(d,self.channels)
        validate(s,self.channels)
        q=d/rms(d)
        projection=(s*q).mean(1,keepdim=True)*q
        residual=s-projection
        ratio=rms(residual)/(rms(s)+1e-6)
        delta=residual*torch.tanh(mean(ratio,self.window)/self.temperature)-projection*0.25
        correction=(self.gain*torch.tanh(self.strength)*delta).permute(0,2,3,1)
        return decoder+skip+correction.to(decoder.dtype)
