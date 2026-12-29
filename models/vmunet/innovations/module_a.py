"""双分支门控能量校准 | 261229_3M_10_sge_rkf_cev"""
from .ops import mag, layout, restore, Correction


class ModuleA(Correction):
    def forward(self, x,z):
        x = x.float()
        u = mag(x)
        v = mag(layout(z))
        delta = layout(z)*(u/(u+v+.01)-.5)+.25*x.tanh()
        return z + restore(self.scale()*delta,z)
