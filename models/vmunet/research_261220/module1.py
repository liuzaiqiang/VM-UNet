import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module1(nn.Module):
    """邻域匹配迁移：对同位置与四邻域候选做软匹配，回归至原跳连的残差。输入输出维度不变。"""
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
        candidates=(s,)+neighbors(s,self.window//2)
        q=d/rms(d)
        scores=[(q*(v/rms(v))).mean(1,keepdim=True) for v in candidates]
        weights=torch.softmax(torch.cat(scores,1)/self.temperature,dim=1)
        matched=sum(v*weights[:,i:i+1] for i,v in enumerate(candidates))
        delta=matched-s
        correction=(self.gain*torch.tanh(self.strength)*delta).permute(0,2,3,1)
        return decoder+skip+correction.to(decoder.dtype)
