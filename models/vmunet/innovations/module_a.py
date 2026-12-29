"""门控矩比校正 | 261229_3M_25_gmr_dvt_cdr"""
from .ops import box, layout, restore, Correction


class ModuleA(Correction):
    def forward(self, x,z):
        x = x.float()
        a=layout(z)
        v=box(x.square())+.01
        w=box(a.square())+.01
        delta=a*((v/w).sqrt().clamp(.5,2)-1)+.25*x.tanh()
        return z + restore(self.scale()*delta,z)
