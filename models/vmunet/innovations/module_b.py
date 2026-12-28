"""CFE | 261228_3M_07_lsg_cfe_mfd"""
from .ops import box, high, mag, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        common = (s+d)/2
        diff = (s-d)/2
        polarity = (high(common)*diff).tanh()
        delta = diff*polarity + high(common)*(mag(diff)-box(mag(diff))).tanh()
        return decoder+skip+restore(self.scale()*delta,decoder)
