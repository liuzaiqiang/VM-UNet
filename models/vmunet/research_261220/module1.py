import torch
from torch import nn
from .ops import mean, neighbors, rms, validate

class Module1(nn.Module):
    """双源一致支持：双源邻域差分的符号一致性和空间梯度可靠度联合调节跳连。输入输出维度不变。"""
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
        sd=neighbors(s,self.window//2)
        dd=neighbors(d,self.window//2)
        xs=[s-v for v in sd]; xd=[d-v for v in dd]
        support=sum((u*v).mean(1,keepdim=True)/(rms(u)*rms(v)) for u,v in zip(xs,xd))/4
        local=s-mean(s,self.window)
        delta=local*torch.tanh(support/self.temperature)-(s-local)*torch.sigmoid(-support/self.temperature)*0.25
        correction=(self.gain*torch.tanh(self.strength)*delta).permute(0,2,3,1)
        return decoder+skip+correction.to(decoder.dtype)
