"""Run from project root. Default uses CPU recurrence, --cuda uses installed dependencies."""
import gc, sys, os, tempfile, importlib, types, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
gpu = '--cuda' in sys.argv
device = 'cuda' if gpu else 'cpu'
if not gpu:
    layers = types.ModuleType('timm.models.layers')
    layers.DropPath = nn.Identity
    layers.to_2tuple = lambda x: (x,x)
    layers.trunc_normal_ = nn.init.trunc_normal_
    for key in ['timm','timm.models','timm.models.layers']:
        sys.modules[key] = layers


def scan(u, dt, A, B, C, D, z, delta_bias, delta_softplus, return_last_state):
    assert delta_softplus and not return_last_state and z is None
    batch, groups, states, length = B.shape
    u = u.reshape(batch,groups,-1,length)
    dt = F.softplus(dt+delta_bias[None,:,None]).reshape_as(u)
    A = A.reshape(groups,-1,states)
    state = 0.
    out = []
    for t in range(length):
        step = dt[...,t,None]
        state = (step*A).exp()*state + step*B[:,:,None,:,t]*u[...,t,None]
        out.append((state*C[:,:,None,:,t]).sum(-1))
    return (torch.stack(out,-1)+u*D.reshape(1,groups,-1,1)).flatten(1,2)


def package(path, key):
    mod = types.ModuleType(key)
    mod.__path__ = [str(path/'models/vmunet')]
    sys.modules[key] = mod
    vm = importlib.import_module(key+'.vmamba')
    if not gpu:
        vm.selective_scan_fn = scan
    return vm,importlib.import_module(key+'.vmunet').VMUNet


def make(pair, classes):
    vm,wrap = pair
    if gpu or '--full' in sys.argv:
        return wrap(num_classes=classes,depths=[2]*4,depths_decoder=[2,2,2,1],drop_path_rate=0.)
    obj = wrap.__new__(wrap)
    nn.Module.__init__(obj)
    obj.num_classes = classes
    obj.vmunet = vm.VSSM(num_classes=classes,depths=[1]*4,depths_decoder=[1]*4,dims=8,dims_decoder=[64,32,16,8],d_state=3,drop_path_rate=0.)
    return obj


def verify(path, original=None):
    key = 'candidate'+path.name.replace('.','')
    pair = package(path,key)
    reg = importlib.import_module(key+'.innovations.registry')
    cfg = reg.configuration()
    assert cfg['flags']==[0]*3, 'unset MODULE*_ENABLED for this matrix'
    for ix,bits in enumerate(['000','100','010','001','110','101','011','111']):
        cfg['flags'] = list(map(int,bits))
        assert reg.configuration({'innovation':cfg})['flags']==cfg['flags']
        torch.manual_seed(37)
        model = make(pair,9)
        reg.attach(model.vmunet,cfg)
        model.to(device)
        size = 224 if gpu else 64
        x = torch.randn(1,1,size,size,device=device)
        if ix==0 and original:
            torch.manual_seed(37)
            ref = make(original,9).to(device)
            assert all(torch.equal(t,ref.state_dict()[k]) for k,t in model.state_dict().items())
            model.load_state_dict(ref.state_dict(),strict=True)
            with torch.no_grad():
                torch.testing.assert_close(model.eval()(x),ref.eval()(x),rtol=0,atol=0)
            del ref
        opt = torch.optim.AdamW(model.parameters(),lr=.0001)
        y = model.train()(x)
        assert y.shape==(1,9,size,size) and y.isfinite().all()
        loss = F.cross_entropy(y,torch.randint(0,9,(1,size,size),device=device))
        loss.backward()
        for k,p in model.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(),k
            if 'mod_' in k or 'shared_router' in k:
                assert p.grad.abs().sum()>0,k
        opt.step()
        with tempfile.TemporaryDirectory() as td, torch.no_grad():
            f = Path(td)/'model.pth'
            torch.save(model.state_dict(),f)
            pred = model.eval()(x)
            del model,opt,y
            reload = make(pair,9)
            reg.attach(reload.vmunet,cfg)
            reload.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
            torch.testing.assert_close(pred,reload.to(device).eval()(x))
            del reload
        print(path.name,'E'+str(ix),bits,'PASS',round(loss.item(),6),flush=True)
        del loss
        gc.collect()
    with torch.no_grad():
        net = make(pair,1)
        reg.attach(net.vmunet,cfg)
        net.to(device).eval()
        for h,w,b in [(224,224,1),(256,256,2),(352,352,1),(224,256,1)]:
            y = net(torch.randn(b,3,h,w,device=device))
            assert y.shape==(b,1,h,w) and ((y>=0)&(y<=1)).all()
        print(path.name,'RGB binary PASS',flush=True)
    with torch.no_grad():
        full = pair[1](num_classes=9,depths=[2]*4,depths_decoder=[2,2,2,1])
        base = sum(p.numel() for p in full.parameters())
        reg.attach(full.vmunet,cfg)
        print(path.name,'PARAM',base,*[sum(p.numel() for k,p in full.named_parameters() if tag in k) for tag in ('mod_a','mod_b','mod_c','shared_router')],flush=True)


if __name__=='__main__':
    if '--batch-tree' in sys.argv:
        orig = package(Path('base'),'original')
        for folder in sorted(Path("out29").glob("261*"))[int(os.getenv("START","1"))-1:int(os.getenv("END","30"))]:
            verify(folder,orig)
    else:
        verify(Path.cwd(),package(Path(os.environ['BASE_DIR']),'original') if 'BASE_DIR' in os.environ else None)
