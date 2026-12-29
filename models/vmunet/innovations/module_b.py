"""局部Cauchy相似 | 261229_3M_29_rsg_csg_map"""
from .ops import box, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        r=s-d
        w=1/(1+r.square()/(box(s.square()+d.square())+.01))
        delta=w*(s+d)-(s+d)*.5 + .25*r
        return decoder+skip+restore(self.scale()*delta,decoder)
