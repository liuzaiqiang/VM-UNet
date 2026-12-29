"""状态门控相关性代理 | 261229_3M_14_pcg_vmf_cen"""
from .ops import box, layout, restore, Correction


class ModuleA(Correction):
    def forward(self, x,z):
        x = x.float()
        a=layout(z); b=x
        mu=box(a*b)-box(a)*box(b)
        v=(box(a.square())-box(a).square()).clamp_min(0)
        w=(box(b.square())-box(b).square()).clamp_min(0)
        delta = a*mu/(v*w+.01).sqrt().clamp_min(.1)+.25*b
        return z + restore(self.scale()*delta,z)
