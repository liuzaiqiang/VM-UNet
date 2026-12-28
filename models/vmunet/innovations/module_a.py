"""MRS | 261228_3M_04_mrs_bcc_fur"""
from .ops import box, high, torch, Correction


class ModuleA(Correction):
    def forward(self, x):
        ref = x
        x = x.float()
        p,q = x.chunk(2,1)
        exchange = (high(p)*box(q,5)).tanh()
        delta = torch.cat([high(p)+exchange,box(q,5)-q-exchange],1)
        return (x+self.scale()*delta).to(ref.dtype).contiguous()
