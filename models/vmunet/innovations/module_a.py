"""SRC | 261228_3M_20_src_arf_scc"""
from .ops import box, high, mag, cos, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        y = sum(ys).reshape_as(x)
        error = x-y
        local = high(error)
        delta = local*cos(box(error),error)+box(error)*mag(local).tanh()
        return (y+self.scale()*delta).flatten(2)
