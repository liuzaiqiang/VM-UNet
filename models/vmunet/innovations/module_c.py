"""FUR | 261228_3M_04_mrs_bcc_fur"""
from .ops import high, mag, cos, pool, lift, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        low = lift(pool(x))
        band = x-low
        reliability = cos(high(low),band)
        reference = lift(mag(high(layout(source))))
        delta = phase(band*reliability)+high(low)*(reference-mag(band)).tanh()
        return ref + restore(self.scale()*delta,ref)
