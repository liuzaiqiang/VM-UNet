"""子像素条件插值 | 261229_3M_08_stk_hjs_tci"""
from .ops import lift, layout, restore, F, Correction


class ModuleC(Correction):
    def forward(self, ref, source):
        x = layout(ref)
        p = layout(source).reshape(x.size(0),2,x.size(1),source.size(1),source.size(2)).mean(1)
        nearest = lift(p)
        bilin = F.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
        w = ((x-nearest).abs()-(x-bilin).abs()).sigmoid()
        delta = w*bilin+(1-w)*nearest-x
        return ref + restore(self.scale()*delta,ref)
