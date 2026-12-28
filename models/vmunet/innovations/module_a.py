"""PSS | 261228_3M_08_pss_rcf_spr"""
from .ops import high, mag, axis, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        mass = mag(x)+1e-4
        def coord(dim):
            return (2*mass.cumsum(dim)-mass)/mass.sum(dim,keepdim=True)-1
        u,v = coord(2),coord(3)
        h,t = axis(x)
        delta = u*(t-x)+v*(h-x)+u*v*high(x)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
