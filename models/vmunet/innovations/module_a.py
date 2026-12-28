"""HFC | 261228_3M_05_hfc_ssa_apm"""
from .ops import box, high, mag, cos, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        detail = high(x)
        persistence = cos(detail,x-box(x,5))
        delta = detail*persistence.sigmoid()-high(detail)*(mag(detail)-box(mag(detail))).tanh()
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
