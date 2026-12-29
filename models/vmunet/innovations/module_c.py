"""压缩软最大与软最小 | 261229_3M_30_xbc_sdv_cms"""
from .ops import layout, restore, torch, Correction, subcells


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        a,b,c,d=subcells(layout(source))
        r=torch.stack((a,b,c,d),2)
        hi=(r*r.softmax(2)).sum(2)
        lo=(r*(-r).softmax(2)).sum(2)
        delta=torch.cat([hi,lo],1)-x
        return ref + restore(self.scale()*delta,ref)
