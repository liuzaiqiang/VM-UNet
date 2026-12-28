"""MDR | 261228_3M_03_smm_prf_mdr"""
from .ops import box, high, mag, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        short,long = high(x),box(x)-box(x,5)
        guide = lift(mag(high(layout(source))))
        gate = (mag(short)-mag(long)-guide).sigmoid()
        delta = gate*short+(1-gate)*long
        return ref + restore(self.scale()*delta,ref)
