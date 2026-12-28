"""LCE | 261228_3M_02_lce_bsg_aad"""
from .ops import box, mag, cos, axis, torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        h,v = axis(x)
        bridge = torch.sigmoid(cos(h,v)-mag(x-box(x)))
        delta = bridge*(h+v-2*x)/2+(1-bridge)*(box(x)-box(x,5))
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
