"""双源分位数中心 | 261229_3M_28_pns_qrt_cmt"""
from .ops import layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        a=s.flatten(2).sort(-1).values; b=d.flatten(2).sort(-1).values
        q=(a[:,:,a.size(-1)//2]-b[:,:,b.size(-1)//2])[:,:,None,None]
        delta=-q + (s-d-q).tanh()
        return decoder+skip+restore(self.scale()*delta,decoder)
