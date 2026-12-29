"""方向导通插值 | 261229_3M_02_szt_sga_dap"""
from .ops import axis, lift, layout, restore, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source).mean(1,keepdim=True)
        u,v = axis(p)
        gx = lift((p-u).abs())
        gy = lift((p-v).abs())
        h,v = axis(x)
        delta = ((h-x)/(1+gx)+(v-x)/(1+gy))/(1/(1+gx)+1/(1+gy))
        return ref + restore(self.scale()*delta,ref)
