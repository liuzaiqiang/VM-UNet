"""解码K近邻代理 | 261229_3M_26_rrb_dkm_max"""
from .ops import mag, layout, restore, torch, Correction, adjacent


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        neighbors=adjacent(s)
        weights=torch.stack([-mag(t-d) for t in neighbors],1).softmax(1)
        delta=sum(t*w for t,w in zip(neighbors,weights.unbind(1)))-s
        return decoder+skip+restore(self.scale()*delta,decoder)
