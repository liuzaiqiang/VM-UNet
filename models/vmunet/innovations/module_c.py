"""MMT | 261228_3M_11_dss_erd_mmt"""
from .ops import box, mag, cos, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        parent = layout(source)
        p,q = parent.chunk(2,1)
        memory = lift((p+q)/2)
        uncertainty = lift(mag(p-q))
        delta = (memory-box(x))*(cos(memory,x)-uncertainty).sigmoid()
        return ref + restore(self.scale()*delta,ref)
