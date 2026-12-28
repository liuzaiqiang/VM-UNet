"""HRF | 261228_3M_09_bsc_hrf_drf"""
from .ops import box, high, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        gap = 1-cos(s,d)
        hard = (gap-box(gap)).tanh()
        delta = hard.relu()*(s-box(d))-(-hard).relu()*high(s)
        return decoder+skip+restore(self.scale()*delta,decoder)
