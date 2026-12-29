"""状态输入软符号对比 | 261229_3M_16_spt_cgm_rkp"""
from .ops import box, mag, torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        u=x/(1+x.abs())
        delta = u-box(u)*torch.exp(-mag(x))
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
