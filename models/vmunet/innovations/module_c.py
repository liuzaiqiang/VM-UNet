"""SPD | 261228_3M_18_lgb_frs_spd"""
from .ops import layout, restore, torch, F, Correction


class ModuleC(Correction):
    def forward(self, ref):
        x = layout(ref)
        a,b,c,d = x[:,:,::2,::2],x[:,:,::2,1::2],x[:,:,1::2,::2],x[:,:,1::2,1::2]
        diag = (a+d-b-c)/4
        contrast = torch.stack([a-d,b-c,c-b,d-a],2)
        coeff = torch.stack([diag,-diag,-diag,diag],2)
        delta = F.pixel_shuffle((contrast*.5+coeff.tanh()).flatten(1,2),2)
        return ref + restore(self.scale()*delta,ref)
