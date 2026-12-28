"""APM | 261228_3M_05_hfc_ssa_apm"""
from .ops import high, mag, cos, pool, lift, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref):
        x = layout(ref)
        detail = phase(x)
        salience = mag(detail)*cos(detail,high(x))
        energy = (salience-lift(pool(salience))).tanh()
        delta = phase(detail*energy)+lift(pool(detail*energy)).tanh()
        return ref + restore(self.scale()*delta,ref)
