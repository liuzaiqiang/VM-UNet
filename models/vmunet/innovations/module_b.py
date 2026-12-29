"""双域频谱相位校正 | 261229_3M_17_ahs_bcf_lcg"""
from .ops import layout, restore, torch, Correction


class ModuleB(Correction):
    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        p=torch.fft.rfft2(s); q=torch.fft.rfft2(d)
        v=(p*q.conj()).real/((p.abs()*q.abs()).clamp_min(.001))
        delta=torch.fft.irfft2((p-q)*v,s=s.shape[-2:])
        return decoder+skip+restore(self.scale()*delta,decoder)
