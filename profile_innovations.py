"""Optional full CUDA benchmark. Keep the repository accounting function intact."""
import gc
import logging
import torch
from models.vmunet.vmunet import VMUNet
from models.vmunet.innovations.registry import configuration, attach
from utils import cal_params_flops


@torch.no_grad()
def run():
    logging.basicConfig(level=logging.INFO)
    x = torch.randn(1,3,224,224,device='cuda')
    for i, bits in enumerate(('000','100','010','001','110','101','011','111')):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        net = VMUNet(num_classes=9, depths=[2]*4, depths_decoder=[2,2,2,1])
        cfg = configuration()
        cfg['flags'] = list(map(int,bits))
        attach(net.vmunet,cfg)
        net.cuda().eval()
        print('E',i,bits,flush=True)
        cal_params_flops(net,224,logging.getLogger('profile'))
        for _ in range(10):
            net(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(50):
            net(x)
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)/50
        print(dict(bits=bits,params=sum(p.numel() for p in net.parameters()),ms=ms,
                   fps=1000/ms,peak_MiB=torch.cuda.max_memory_allocated()/2**20),flush=True)
        del net


if __name__=='__main__':
    run()
