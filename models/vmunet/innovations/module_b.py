"""SRS | 261228_3M_06_gss_srs_prr"""
from .ops import high, dot, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        ratio = dot(s,d)/(dot(d,d)+1e-4)
        overlap = ratio.clamp(0,1)*d
        consistent = cos(high(s),high(d)).relu()
        delta = -overlap*consistent+high(s-overlap)*(1-consistent)
        return decoder+skip+restore(self.scale()*delta,decoder)
