"""原型字典投影 | 261229_3M_07_cfl_pdl_mmx"""
from .ops import spatial, layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p = spatial(d)
        q = spatial(s)
        w = ((s*p).sum(1,keepdim=True)/((p.square().sum(1,keepdim=True)+.01).sqrt()*(s.square().sum(1,keepdim=True)+.01).sqrt())).tanh()
        delta = w*p + (1-w.abs())*q - (s+d)/2
        return decoder+skip+restore(self.scale()*delta,decoder)
