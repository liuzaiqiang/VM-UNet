"""双源T分布融合 | 261229_3M_11_rsc_ttr_bsh"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        m = (s+d)/2
        e = s-d
        w = 1/(1+box(e.square())/(box(m.square())+.01))
        delta = w*(s-box(d))+(1-w)*(box(s)-s)
        return decoder+skip+restore(self.scale()*delta,decoder)
