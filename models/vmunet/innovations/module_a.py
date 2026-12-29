"""扫描输入频谱阈控 | 261229_3M_22_fsp_fcc_sfr"""
from .ops import torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        z=torch.fft.rfft2(x)
        norm=z.abs().mean((-1,-2),keepdim=True)+.01
        delta=torch.fft.irfft2(z/(1+z.abs()/norm)-z,s=x.shape[-2:])
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
