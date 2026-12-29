"""双源散度向量 | 261229_3M_30_xbc_sdv_cms"""
from .ops import layout, restore, Correction, forwarddiff


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a,b=forwarddiff(s-d)
        delta=-(a+b)+.25*(s-d)
        return decoder+skip+restore(self.scale()*delta,decoder)
