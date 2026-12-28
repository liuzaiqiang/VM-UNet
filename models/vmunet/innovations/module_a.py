"""LGB | 261228_3M_18_lgb_frs_spd"""
from .ops import box, high, mag, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        y = sum(ys).reshape_as(x)
        complexity = mag(high(x))
        ratio = complexity/(complexity+box(complexity)+1e-4)
        delta = ratio*high(x)-(1-ratio)*high(y)+high(ratio)*box(y)
        return (y+self.scale()*delta).flatten(2)
