"""局部回归残差融合 | 261229_3M_09_xdr_pco_lps"""
from .ops import box, dot, cos, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p = box(d)
        q = box(s)
        res_s = s-dot(s,p)/(dot(p,p)+.01)*p
        res_d = d-dot(d,q)/(dot(q,q)+.01)*q
        delta = (res_s+res_d)*(1-cos(res_s,res_d).abs())
        return decoder+skip+restore(self.scale()*delta,decoder)
