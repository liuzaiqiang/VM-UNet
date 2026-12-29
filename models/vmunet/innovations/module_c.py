"""置信传播上采样 | 261229_3M_01_rwm_irm_cpa"""
from .ops import box, high, layout, restore, F, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source).reshape(x.size(0),2,x.size(1),source.size(1),source.size(2)).mean(1)
        q = F.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
        # precision propagated from parent, use disagreement with bilinear estimate
        delta = (q-x)/(1+F.interpolate(box(high(p).square()),size=x.shape[-2:],mode='nearest'))
        return ref + restore(self.scale()*delta,ref)
