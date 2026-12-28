"""LTC | 261228_3M_16_ltc_msf_sac"""
from .ops import cos, F, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        p = F.pad(x,(1,1,1,1),mode='replicate')
        pairs = [(p[:,:,1:-1,:-2],p[:,:,1:-1,2:]),(p[:,:,:-2,1:-1],p[:,:,2:,1:-1])]
        delta = sum(((a+b)/2-x)*cos(a,b).relu()*(1-cos(x,a).relu()) for a,b in pairs)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
