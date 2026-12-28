"""CRR | 261228_3M_15_fsi_fcs_crr"""
from .ops import mag, cos, pool, lift, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b = layout(source).chunk(2,1)
        parent = (a+b)/2
        error = parent-pool(x)
        delta = lift(error)*cos(x,lift(parent))+phase(x)*lift(mag(error)).tanh()
        return ref + restore(self.scale()*delta,ref)
