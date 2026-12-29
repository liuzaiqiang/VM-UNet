"""局部方差混合 | 261229_3M_14_pcg_vmf_cen"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        u=(box(s.square())-box(s).square()).clamp_min(0)
        v=(box(d.square())-box(d).square()).clamp_min(0)
        delta=(u-v)/(u+v+.01)*(s+d)
        return decoder+skip+restore(self.scale()*delta,decoder)
