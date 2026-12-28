"""BSG | 261228_3M_02_lce_bsg_aad"""
from .ops import box, high, mag, cos, axis, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        h,v = axis(s)
        edge = mag(h-s)+mag(v-s)
        support = cos(high(d),high(s))
        delta = high(s)*edge/(edge+box(edge)+1e-4)*(1+support)-high(d)*support.relu()
        return decoder+skip+restore(self.scale()*delta,decoder)
