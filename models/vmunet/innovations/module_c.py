"""粗尺度秩约束投影 | 261229_3M_16_spt_cgm_rkp"""
from .ops import dot, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p=layout(source); a,b=p.chunk(2,1)
        u=lift(a); v=lift(b)
        delta = (u*dot(x,u)/(dot(u,u)+.01)+v*dot(x,v)/(dot(v,v)+.01))/2-x
        return ref + restore(self.scale()*delta,ref)
