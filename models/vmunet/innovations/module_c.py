"""频谱受限重建 | 261229_3M_22_fsp_fcc_sfr"""
from .ops import layout, restore, torch, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        z=torch.fft.rfft2(x)
        h,w=x.shape[-2:]
        f=torch.fft.fftfreq(h,device=x.device)[:,None].square()+torch.fft.rfftfreq(w,device=x.device)[None,:].square()
        delta=torch.fft.irfft2(z*f/(1+f),s=x.shape[-2:])
        return ref + restore(self.scale()*delta,ref)
