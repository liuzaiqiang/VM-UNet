"""FSI | 261228_3M_15_fsi_fcs_crr"""
from .ops import box, high, mag, cos, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        low = box(x,5)
        mid = box(x)-low
        hi = high(x)
        delta = hi*cos(low,mid)+mid*cos(hi,mid)-low*mag(hi-mid).tanh()
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
