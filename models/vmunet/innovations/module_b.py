"""Kalman式新息 | 261229_3M_10_sge_rkf_cev"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        r = s-d
        noise = box(r.square())+.01
        prior = box(d.square())+.01
        k = prior/(prior+noise)
        delta = (2*k-1)*r + .25*(box(r)-r)
        return decoder+skip+restore(self.scale()*delta,decoder)
