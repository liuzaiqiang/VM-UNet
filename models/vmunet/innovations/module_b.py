"""SSA | 261228_3M_05_hfc_ssa_apm"""
from .ops import box, high, mag, cos, layout, restore, nn, torch, F, Correction


class ModuleB(Correction):
    def __init__(self, channels, gain):
        super().__init__(channels, gain)
        self.flow = nn.Conv2d(3,2,3,padding=1)

    def forward(self, decoder, skip):
        if decoder.shape != skip.shape:
            raise ValueError("Skip shape mismatch")
        d, s = layout(decoder), layout(skip)
        h,w = s.shape[-2:]
        flow = self.flow(torch.cat([mag(s-d),cos(s,d),mag(high(d))],1)).float().tanh()
        flow = (flow-box(flow))*.5*(1-cos(s,d).relu())
        u,v = torch.meshgrid(torch.arange(h,device=s.device),torch.arange(w,device=s.device),indexing='ij')
        grid = torch.stack([(2*v+1+2*flow[:,0])/w-1,(2*u+1+2*flow[:,1])/h-1],-1)
        aligned = F.grid_sample(s,grid,padding_mode='border',align_corners=False)
        delta = aligned-s
        return decoder+skip+restore(self.scale()*delta,decoder)
