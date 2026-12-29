"""逐通道累积质量差 | 261229_3M_21_rcm_emd_pvr"""
from .ops import layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p=s.abs().softmax(1); q=d.abs().softmax(1)
        dist=(p.cumsum(1)-q.cumsum(1))
        delta=dist*(s+d)
        return decoder+skip+restore(self.scale()*delta,decoder)
