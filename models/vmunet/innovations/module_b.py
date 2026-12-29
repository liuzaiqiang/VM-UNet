"""频率竞争混合 | 261229_3M_22_fsp_fcc_sfr"""
from .ops import layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p=torch.fft.rfft2(s); q=torch.fft.rfft2(d)
        w=(p.abs()-q.abs())/(p.abs()+q.abs()+.01)
        delta=torch.fft.irfft2(w*(p+q),s=s.shape[-2:])
        return decoder+skip+restore(self.scale()*delta,decoder)
