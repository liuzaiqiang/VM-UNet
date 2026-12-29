"""Laplacian金字塔重建 | 261229_3M_09_xdr_pco_lps"""
from .ops import high, mag, pool, layout, restore, F, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source)
        coarse = F.interpolate(p.reshape(p.size(0),2,x.size(1),*p.shape[-2:]).mean(1),scale_factor=2,mode='bilinear',align_corners=False)
        lap = x-F.interpolate(pool(x),scale_factor=2,mode='bilinear',align_corners=False)
        delta = high(coarse)+lap/(1+mag(lap))
        return ref + restore(self.scale()*delta,ref)
