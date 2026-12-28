"""SAN | 261228_3M_13_san_drc_gar"""
from .ops import high, mag, axis, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        h,v = axis(x)
        conductance = (mag(v-x)-mag(h-x)).tanh()
        delta = (h-v)*conductance+high(x)*high(conductance).tanh()
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
