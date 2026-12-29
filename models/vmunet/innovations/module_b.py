"""Huber新息滤波 | 261229_3M_18_tsc_hfg_bmd"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        r=s-d
        delta=r/(1+r.abs())*(1+box(r).abs())-.25*r
        return decoder+skip+restore(self.scale()*delta,decoder)
