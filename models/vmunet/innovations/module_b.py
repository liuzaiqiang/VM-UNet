"""概率质量迁移 | 261229_3M_13_csr_smt_rip"""
from .ops import layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p=s.abs().sum(1,keepdim=True)+.01
        q=d.abs().sum(1,keepdim=True)+.01
        mass=(p-q)/(p+q)
        delta = mass*(s+d) - mass.square()*(s-d)
        return decoder+skip+restore(self.scale()*delta,decoder)
