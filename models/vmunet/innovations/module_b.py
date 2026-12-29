"""有符号图消息 | 261229_3M_02_szt_sga_dap"""
from .ops import layout, restore, Correction, graph


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        delta = graph(s,d,mode='signed')
        return decoder+skip+restore(self.scale()*delta,decoder)
