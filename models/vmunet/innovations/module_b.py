"""SDC | 261228_3M_01_daf_sdc_dur"""
from .ops import box, high, spatial, layout, restore, nn, Correction


class ModuleB(Correction):
    def __init__(self, channels, gain):
        super().__init__(channels, gain)
        self.project = nn.Conv2d(channels,channels,1,groups=channels,bias=False)

    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        gap = self.project(s-d).float()
        bias = spatial(gap)
        residual = (gap-bias).tanh()
        delta = (s-box(d))*residual - high(s)*bias.tanh()
        return decoder+skip+restore(self.scale()*delta,decoder)
