"""路径乘积符号共识 | 261229_3M_15_rms_cca_pwp"""
from .ops import torch, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        r = [v.reshape_as(x) for v in ys]
        p = torch.stack([t.tanh() for t in r],1).prod(1)
        delta = p*sum(r) - .25*sum(r)
        return sum(ys) + (self.scale()*delta).flatten(2)
