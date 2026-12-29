"""梯度符号一致选择 | 261229_3M_24_pls_egs_ups"""
from .ops import layout, restore, Correction, forwarddiff


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a,b=forwarddiff(s); c,e=forwarddiff(d)
        g=(a*c+b*e)/(a.square()+b.square()+c.square()+e.square()+.01)
        delta=g*(s+d)-.25*(s-d)
        return decoder+skip+restore(self.scale()*delta,decoder)
