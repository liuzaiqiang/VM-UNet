"""四向稳健似然校正 | 261229_3M_01_rwm_irm_cpa"""
from .ops import mag, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        r = [v.reshape_as(x) for v in ys]
        m = sum(r)/4
        # posterior residual weighted by robust likelihood
        w = [1/(1+mag(t-m)/(mag(m)+.01)) for t in r]
        delta = sum((a-m)*b for a,b in zip(r,w))/sum(w)*4
        return sum(ys) + (self.scale()*delta).flatten(2)
