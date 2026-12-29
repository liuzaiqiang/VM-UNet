"""子块方差恢复 | 261229_3M_21_rcm_emd_pvr"""
from .ops import pool, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        m=lift(pool(x))
        e=x-m
        p=layout(source)
        v=lift(p.reshape(p.size(0),2,x.size(1),*p.shape[-2:]).var(1,unbiased=False))
        delta=e*((v+.01)/(lift(pool(e.square()))+.01)).sqrt().clamp(.5,2)-e+.1*m
        return ref + restore(self.scale()*delta,ref)
