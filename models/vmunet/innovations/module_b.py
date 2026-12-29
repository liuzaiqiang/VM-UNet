"""局部中位差滤波 | 261229_3M_04_phr_mdf_har"""
from .ops import box, layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        m = torch.stack((s,d,box(s),box(d),box((s+d)/2)),1).median(1).values
        delta = 2*m-s-d
        return decoder+skip+restore(self.scale()*delta,decoder)
