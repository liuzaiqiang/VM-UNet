"""CPU 模块测试（需 Torch）；GPU 真实模型回归（需 CUDA/selective scan）。"""
import unittest
import io
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch unavailable")
class Modules(unittest.TestCase):
    def test_standalone(self):
        from models.vmunet.research_261220.module1 import Module1
        from models.vmunet.research_261220.module2 import Module2
        for cls in (Module1, Module2):
            for h,w in ((8,12),(16,20),(32,32)):
                for window in (3,5):
                    torch.manual_seed(42)
                    m=cls(8,window=window)
                    x=torch.randn(2,8,h,w,requires_grad=True)
                    y=torch.randn_like(x,requires_grad=True)
                    inputs=(x.permute(0,2,3,1),y.permute(0,2,3,1)) if cls is Module1 else (x,)
                    result=m(*inputs)
                    self.assertEqual(result.shape,inputs[0].shape)
                    self.assertTrue(torch.isfinite(result).all())
                    result.square().mean().backward()
                    for p in m.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                    opt=torch.optim.AdamW(m.parameters())
                    opt.step()
                    buf=io.BytesIO()
                    torch.save(m.state_dict(),buf); buf.seek(0)
                    copy=cls(8,window=window)
                    copy.load_state_dict(torch.load(buf),strict=True)
                    m.eval(); copy.eval()
                    torch.testing.assert_close(m(*inputs),copy(*inputs),rtol=0,atol=0)

    def test_gpu_matrix(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from models.vmunet.vmunet import VMUNet
        from models.vmunet.research_261220.factory import build_model
        kw=dict(input_channels=3,num_classes=9,depths=[2,2,2,2],depths_decoder=[2,2,2,1],drop_path_rate=.2)
        common=dict(module1_gain=.1,module2_gain=.1,module1_window=3,module2_window=3,module1_temperature=1.,module2_temperature=1.)
        torch.manual_seed(42)
        ref=VMUNet(**kw).cuda().eval()
        x=torch.randn(1,1,64,64,device="cuda")
        with torch.no_grad(): expected=ref(x)
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            torch.manual_seed(42)
            m=build_model(SimpleNamespace(use_module1=a,use_module2=b,**common),**kw).cuda()
            if not (a or b):
                self.assertIs(type(m),VMUNet)
                self.assertEqual(list(m.state_dict()),list(ref.state_dict()))
                m.load_state_dict(ref.state_dict(),strict=True)
                m.eval()
                with torch.no_grad(): torch.testing.assert_close(m(x),expected,rtol=0,atol=0)
            for k,flag in (("module1",a),("module2",b)):
                self.assertEqual(hasattr(m,k),bool(flag))
            m.train(); out=m(x)
            self.assertEqual(tuple(out.shape),(1,9,64,64))
            out.square().mean().backward()
            for n,p in m.named_parameters():
                if n.startswith(("module1.","module2.")):
                    self.assertIsNotNone(p.grad,n)
                    self.assertTrue(torch.isfinite(p.grad).all(),n)
            del m,out
