"""路径截尾中心 | 261229_3M_11_rsc_ttr_bsh"""
from .ops import torch, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        r = torch.stack([v.reshape_as(x) for v in ys],1)
        m = r.sort(1).values[:,1:3].mean(1)
        delta = 4*m-r.sum(1)
        return sum(ys) + (self.scale()*delta).flatten(2)
