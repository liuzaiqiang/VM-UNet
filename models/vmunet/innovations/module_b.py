"""逆方差精度融合 | 261229_3M_01_rwm_irm_cpa"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        v = box((s-box(s)).square())+.001
        u = box((d-box(d)).square())+.001
        p = u/(u+v)
        delta = (2*p-1)*(s-d)
        return decoder+skip+restore(self.scale()*delta,decoder)
