"""Hellinger通道质量重分配 | 261229_3M_06_sbr_cot_pgr"""
from .ops import layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a = s.softmax(1); b = d.softmax(1)
        m = (a+b)/2
        # Hellinger barycenter with channel-mass redistribution
        delta = (4*(a*b).clamp_min(1e-12).sqrt()-4*m)*(s+d)*s.size(1)
        delta = delta.tanh()
        return decoder+skip+restore(self.scale()*delta,decoder)
