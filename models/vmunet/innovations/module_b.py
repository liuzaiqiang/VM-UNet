"""SFS | 261228_3M_14_sde_sfs_ekt"""
from .ops import high, spatial, layout, restore, nn, torch, Correction


class ModuleB(Correction):
    def __init__(self, channels, gain):
        super().__init__(channels, gain)
        self.cut = nn.Parameter(torch.zeros(1,channels,1,1))

    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        importance = (s-d).abs()
        threshold = spatial(importance)*self.cut.sigmoid()
        sparse = (importance-threshold).relu()/(importance+1e-4)
        delta = (sparse-1)*s+high(sparse*s)
        return decoder+skip+restore(self.scale()*delta,decoder)
