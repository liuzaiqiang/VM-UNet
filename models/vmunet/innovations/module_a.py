"""四向逆幅度置信 | 261229_3M_21_rcm_emd_pvr"""
from .ops import torch, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        r=torch.stack([v.reshape_as(x) for v in ys],1)
        w=(r.abs().mean(2,keepdim=True)+.01).reciprocal()
        rank=w/w.sum(1,keepdim=True)
        delta=(4*rank*r-r).sum(1)
        return sum(ys) + (self.scale()*delta).flatten(2)
