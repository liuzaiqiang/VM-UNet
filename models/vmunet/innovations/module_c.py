"""SAC | 261228_3M_16_ltc_msf_sac"""
from .ops import box, mag, pool, lift, layout, restore, F, Correction


class ModuleC(Correction):
    def forward(self, ref):
        x = layout(ref)
        smooth = lift(pool(x))
        peak = lift(F.max_pool2d(x,2,2))
        complexity = lift(pool(mag(x-smooth)))
        w = (complexity-box(complexity,5)).sigmoid()
        delta = w*(peak-x)+(1-w)*(smooth-x)
        return ref + restore(self.scale()*delta,ref)
