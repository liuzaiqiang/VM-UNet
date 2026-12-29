"""反向样条差补偿 | 261229_3M_13_csr_smt_rip"""
from .ops import mag, layout, restore, F, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p=layout(source)
        p=p.reshape(p.size(0),2,x.size(1),*p.shape[-2:]).mean(1)
        b=F.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
        c=F.interpolate(p,size=x.shape[-2:],mode='bicubic',align_corners=False)
        delta=(c-b)/(1+mag(x-c))+.25*(c-x)
        return ref + restore(self.scale()*delta,ref)
