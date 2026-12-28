"""PSA | 261228_3M_17_csp_fdc_psa"""
from .ops import box, high, cos, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b = layout(source).chunk(2,1)
        gate = cos(a,box(b)).sigmoid()
        memory = lift(a*gate+b*(1-gate))
        delta = (memory-x)*cos(memory,box(x)).sigmoid()+high(x)*(1-lift(gate))
        return ref + restore(self.scale()*delta,ref)
