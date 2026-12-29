"""极值差分扩展 | 261229_3M_26_rrb_dkm_max"""
from .ops import lift, layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p=layout(source);a,b=p.chunk(2,1)
        hi=lift(torch.maximum(a,b));lo=lift(torch.minimum(a,b))
        delta=(hi-x).relu()-(x-lo).relu() + .25*(hi+lo-2*x)
        return ref + restore(self.scale()*delta,ref)
