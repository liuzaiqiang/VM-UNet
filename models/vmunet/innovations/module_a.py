"""方向重构误差 | 261229_3M_26_rrb_dkm_max"""
from .ops import mag, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        r=[v.reshape_as(x) for v in ys]
        w=[1/(1+mag(t-x)) for t in r]
        delta=sum(t*v for t,v in zip(r,w))*4/sum(w)-sum(r)
        return sum(ys) + (self.scale()*delta).flatten(2)
