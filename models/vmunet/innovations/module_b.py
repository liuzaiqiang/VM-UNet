"""残差邻域传播 | 261229_3M_19_sec_rnp_bgp"""
from .ops import layout, restore, Correction, graph


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        delta=graph(s-d,d,mode='bilateral')
        return decoder+skip+restore(self.scale()*delta,decoder)
