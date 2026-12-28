"""SCC | encoder projection reused without registering duplicate weights."""
from .ops import Correction, F, restore, torch


class ModuleC(Correction):
    def forward(self, ref, source, merge):
        # Re-encode the expanded feature at the matching spatial scale.
        error = (source.float()-merge(ref).float()).tanh()
        # Adjoint of the linear part only. This is not an inverse of LayerNorm.
        back = F.linear(error,merge.reduction.weight.t()).float()
        b,h,w,_ = back.shape
        # PatchMerging groups (00,10,01,11), then channels.
        delta = back.reshape(b,h,w,2,2,-1).permute(0,5,1,4,2,3)
        delta = delta.reshape(b,-1,h*2,w*2)
        return ref + restore(self.scale()*delta,ref)
