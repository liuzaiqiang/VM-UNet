"""FRS | 261228_3M_18_lgb_frs_spd"""
from .ops import box, high, mag, cos, spatial, layout, restore, nn, torch, Correction


class ModuleB(Correction):
    def __init__(self, channels, gain):
        super().__init__(channels, gain)
        self.foreground = nn.Conv2d(3,1,3,padding=1)

    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        local = mag(s)-box(mag(s),5)
        regional = mag(d)-spatial(mag(d))
        response = self.foreground(torch.cat([local,regional,cos(s,d)],1)).float().sigmoid()
        delta = response*(s-box(d))-(1-response)*high(s)
        return decoder+skip+restore(self.scale()*delta,decoder)
