"""RCF | 261228_3M_08_pss_rcf_spr"""
from .ops import box, mag, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        inner = box(s)
        ring = box(s,7)-(s+inner)/2
        context = box(d,7)-(d+box(d))/2
        margin = mag(ring)-mag(context)
        delta = (s-inner)*margin.tanh()-ring*cos(ring,context)
        return decoder+skip+restore(self.scale()*delta,decoder)
