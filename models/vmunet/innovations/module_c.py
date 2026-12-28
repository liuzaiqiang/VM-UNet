"""PRR | 261228_3M_06_gss_srs_prr"""
from .ops import box, high, mag, cos, lift, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        parent = lift(mag(layout(source)))
        first = (box(x)-x)*(parent-mag(x)).sigmoid()
        second = phase(x+first)
        delta = first+second*cos(high(x),second)
        return ref + restore(self.scale()*delta,ref)
