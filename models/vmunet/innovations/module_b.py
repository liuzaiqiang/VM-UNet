"""通道几何均值 | 261229_3M_16_spt_cgm_rkp"""
from .ops import layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a=s.abs(); b=d.abs()
        g=(a*b+.0001).sqrt()*torch.tanh(s+d)
        delta = 2*g-s-d
        return decoder+skip+restore(self.scale()*delta,decoder)
