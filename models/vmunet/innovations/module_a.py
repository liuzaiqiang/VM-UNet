"""DCR | 261228_3M_10_dcr_csm_spe"""
from .ops import high, cos, Correction


class ModuleA(Correction):
    def forward(self, x, ys):
        x = x.float()
        routes = [v.reshape_as(x) for v in ys]
        total = sum(routes)
        redundancy = [cos(t,total-t) for t in routes]
        center = sum(redundancy)/4
        delta = sum((center-r)*high(t) for t,r in zip(routes,redundancy))
        return (total+self.scale()*delta).flatten(2)
