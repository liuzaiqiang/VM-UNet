import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module1(nn.Module):
    """统计尺度校准：按局部均值能量与方差估计跳连和解码特征的统计失衡。输入输出维度不变。"""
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
        ms,md=mean(s,self.window),mean(d,self.window)
        vs=mean((s-ms).square(),self.window)
        vd=mean((d-md).square(),self.window)
        ratio=((vd+1e-5)/(vs+1e-5)).log().clamp(-3,3)
        delta=(s-ms)*torch.tanh(ratio/(2*self.temperature))
        correction=(self.gain*torch.tanh(self.strength)*delta).permute(0,2,3,1)
        return decoder+skip+correction.to(decoder.dtype)
