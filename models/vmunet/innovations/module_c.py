"""GAR | 261228_3M_13_san_drc_gar"""
from .ops import mag, cos, axis, lift, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        ph,pv = axis(layout(source))
        prior = lift(mag(ph)-mag(pv))
        w = (prior+mag(x-v)-mag(x-h)).sigmoid()
        delta = phase(w*h+(1-w)*v-x)*(1-cos(h,v).relu())
        return ref + restore(self.scale()*delta,ref)
