"""IBF | 261228_3M_19_wre_ibf_mgr"""
from .ops import high, cos, layout, restore, nn, Correction


class ModuleB(Correction):
    def __init__(self, channels, gain):
        super().__init__(channels, gain)
        self.code = nn.Sequential(nn.Conv2d(channels,channels//8,1),nn.SiLU(),nn.Conv2d(channels//8,channels,1))

    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        code = self.code(s-d).float()
        quality = cos(code,s)-cos(code,d)
        delta = code*quality.sigmoid()-high(s)*(-quality).sigmoid()
        return decoder+skip+restore(self.scale()*delta,decoder)
