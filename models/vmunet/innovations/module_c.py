"""DUR | 261228_3M_01_daf_sdc_dur"""
from .ops import mag, axis, phase, layout, restore, nn, torch, Correction


class ModuleC(Correction):
    def __init__(self, channels, gain):
        super().__init__(channels, gain)
        self.route = nn.Conv2d(3,3,1)

    def forward(self, ref, source):
        x = layout(ref)
        h,v = axis(x)
        evidence = torch.cat([mag(x-h),mag(x-v),mag(phase(x))],1)
        weights = self.route(evidence).float().softmax(1)
        delta = weights[:,:1]*(h-x)+weights[:,1:2]*(v-x)+weights[:,2:]*phase(x)
        delta = phase(delta)
        return ref + restore(self.scale()*delta,ref)
