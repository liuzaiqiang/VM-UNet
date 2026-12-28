"""DRC | 261228_3M_13_san_drc_gar"""
from .ops import box, high, mag, cos, layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        cs = cos(s,box(s)) - mag(high(s))
        cd = cos(d,box(d)) - mag(high(d))
        common = torch.minimum(cs,cd)
        delta = (s-d)*(cs-cd).tanh()+high(s+d)*common.tanh()
        return decoder+skip+restore(self.scale()*delta,decoder)
