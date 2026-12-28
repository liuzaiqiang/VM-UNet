"""LSG | 261228_3M_07_lsg_cfe_mfd"""
from .ops import box, high, mag, cos, layout, restore, Correction


class ModuleA(Correction):
    def forward(self, x, z):
        x = x.float()
        detail = mag(high(x))
        texture = box(detail)-detail
        delta = layout(z)*texture.tanh()+high(x)*cos(x,box(x))
        return z + restore(self.scale()*delta,z)
