"""门控通道集中度 | 261229_3M_20_ctc_lsh_cmc"""
from .ops import layout, restore, Correction


class ModuleA(Correction):
    def forward(self, x,z):
        x = x.float()
        p=x.abs().softmax(1)
        g=(p.square().sum(1,keepdim=True)*x.size(1)).log1p()
        delta = layout(z)*g.tanh()-.25*x
        return z + restore(self.scale()*delta,z)
