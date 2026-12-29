"""解码相对熵 | 261229_3M_05_pbi_rel_jis"""
from .ops import layout, restore, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p = (s.abs()+.01)/(s.abs()+d.abs()+.02)
        entropy = -(p*p.log()+(1-p)*(1-p).log())/.693147
        delta = (2*p-1)*(1-entropy)*(s+d)
        return decoder+skip+restore(self.scale()*delta,decoder)
