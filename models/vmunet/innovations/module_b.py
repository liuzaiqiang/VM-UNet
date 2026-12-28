"""SNF | 261228_3M_12_gsf_snf_lfp"""
from .ops import box, high, mag, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        noise = mag(high(s))
        outlier = (noise-box(noise)).relu()/(noise+1e-4)
        delta = -high(s)*outlier*(1-cos(high(s),high(d)).relu())
        return decoder+skip+restore(self.scale()*delta,decoder)
