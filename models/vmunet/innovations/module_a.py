"""SDE | 261228_3M_14_sde_sfs_ekt"""
from .ops import spatial, torch, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        y = sum(ys).reshape_as(x)
        a,b = y.chunk(2,1)
        ca,cb = a-spatial(a),b-spatial(b)
        cross = spatial(ca*cb)
        remove = lambda t: t*(cross/(spatial(t.square())+1e-4)).clamp(-1,1)
        delta = -torch.cat([remove(cb),remove(ca)],1)
        return (y+self.scale()*delta).flatten(2)
