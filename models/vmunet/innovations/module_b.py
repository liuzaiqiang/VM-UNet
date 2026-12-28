"""MSF | 261228_3M_16_ltc_msf_sac"""
from .ops import cos, layout, restore, F, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        upper = F.max_pool2d(s,3,1,1)
        lower = -F.max_pool2d(-s,3,1,1)
        position = (2*s-upper-lower)/(upper-lower+1e-4)
        delta = position*(upper-lower)*cos(d,(upper+lower)/2)
        return decoder+skip+restore(self.scale()*delta,decoder)
