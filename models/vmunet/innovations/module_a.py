"""SMM | 261228_3M_03_smm_prf_mdr"""
from .ops import box, high, mag, cos, torch, Correction


class ModuleA(Correction):
    def forward(self, x, dts):
        x = x.float()
        rough = mag(high(x))
        contrast = (rough-box(rough))/(rough+box(rough)+1e-4)
        delta = contrast - cos(x,box(x))*torch.tanh(box(x))
        row = delta.flatten(2)
        col = delta.transpose(2,3).flatten(2)
        routes = torch.stack((row,col),1)
        ordered = torch.cat((routes,routes.flip(-1)),1)
        return dts.float()+self.scale().transpose(1,2)*ordered.tanh()
