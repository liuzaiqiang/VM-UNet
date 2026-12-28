"""ARF | 261228_3M_20_src_arf_scc"""
from .ops import high, mag, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        diff = s-d
        excess = (mag(s)-mag(d)).tanh()
        delta = diff*excess+high(diff)*(1-cos(s,d).abs())
        return decoder+skip+restore(self.scale()*delta,decoder)
