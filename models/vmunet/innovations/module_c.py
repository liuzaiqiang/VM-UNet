"""MFD | 261228_3M_07_lsg_cfe_mfd"""
from .ops import box, high, mag, cos, axis, pool, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref):
        x = layout(ref)
        low = lift(pool(x))
        h,v = axis(x-low)
        diagonal = (x-low)-(h+v)/2
        delta = (h-v)*cos(low,box(x)) + diagonal*mag(high(low)).tanh()
        return ref + restore(self.scale()*delta,ref)
