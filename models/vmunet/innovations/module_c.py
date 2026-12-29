"""多相凸重组 | 261229_3M_15_rms_cca_pwp"""
from .ops import lift, layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(x)
        m=(a+b+c+d)/4
        p=torch.stack([-(v-m).abs() for v in (a,b,c,d)],2).softmax(2)
        t=sum(v*w for v,w in zip((a,b,c,d),p.unbind(2)))
        delta=lift(t)-x
        return ref + restore(self.scale()*delta,ref)
