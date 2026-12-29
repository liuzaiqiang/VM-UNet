"""局部岭回归传递 | 261229_3M_23_atw_lrp_csp"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        beta=box(s*d)/(box(d.square())+.02)
        delta=(beta.clamp(-2,2)-1)*d + .25*(s-beta*d)
        return decoder+skip+restore(self.scale()*delta,decoder)
