"""AAD | 261228_3M_02_lce_bsg_aad"""
from .ops import box, high, mag, cos, phase, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref):
        x = layout(ref)
        texture = phase(x)
        persistence = cos(texture,high(x))
        alias = (mag(texture)-mag(box(x)-box(x,5))).sigmoid()
        delta = (box(x)-x)*alias*(1-persistence.relu())+phase(high(x))*.25*persistence
        return ref + restore(self.scale()*delta,ref)
