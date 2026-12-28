"""DAF | 261228_3M_01_daf_sdc_dur"""
from .ops import box, cos, torch, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        r = torch.stack([v.reshape_as(x) for v in ys],1)
        agreement = torch.stack([cos(v,x) for v in r.unbind(1)],1)
        opposite = agreement[:,[1,0,3,2]]
        weights = (agreement - .5*opposite + .25*torch.tanh(agreement-box(agreement.squeeze(2)).unsqueeze(2))).softmax(1)
        delta = ((4*weights-1)*r).sum(1)
        return (r.sum(1)+self.scale()*delta).flatten(2)
