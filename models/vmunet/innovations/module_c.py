"""通道分组重建 | 261229_3M_25_gmr_dvt_cdr"""
from .ops import lift, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b=x.chunk(2,1)
        p=layout(source)
        u,v=p.reshape(p.size(0),2,x.size(1),*p.shape[-2:]).mean(1).chunk(2,1)
        delta=torch.cat([lift(u)-b,lift(v)-a],1)
        return ref + restore(self.scale()*delta,ref)
