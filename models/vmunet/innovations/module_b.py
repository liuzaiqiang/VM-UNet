"""局部互信息代理 | 261229_3M_27_brs_lmi_dss"""
from .ops import box, layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        u=box(s*d)-box(s)*box(d)
        v=(box(s.square())-box(s).square()).clamp_min(0)
        w=(box(d.square())-box(d).square()).clamp_min(0)
        rho=(u.square()/(v*w+.01)).clamp(0,.99)
        delta=-torch.log1p(-rho)*(s-d)
        return decoder+skip+restore(self.scale()*delta,decoder)
