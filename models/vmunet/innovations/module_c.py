"""保边双线性锐化 | 261229_3M_11_rsc_ttr_bsh"""
from .ops import high, mag, layout, restore, torch, F, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source)
        p = p.reshape(p.size(0),2,x.size(1),*p.shape[-2:]).mean(1)
        b = F.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
        delta = high(b)*torch.exp(-mag(x-b))+.25*(b-x)
        return ref + restore(self.scale()*delta,ref)
