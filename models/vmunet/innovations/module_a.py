"""GSF | 261228_3M_12_gsf_snf_lfp"""
from .ops import high, mag, cos, axis, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        a,b,c,d = [t.reshape_as(x) for t in ys]
        h,v = axis(x)
        gx,gy = mag(h-x),mag(v-x)
        vote = (gy-gx)/(gy+gx+1e-4)
        delta = vote*(a+b-c-d)+(1-vote.abs())*(a-b+c-d)*cos(high(x),a+b+c+d)
        return (a+b+c+d+self.scale()*delta).flatten(2)
