import os
import subprocess
from torch import nn
from .module_a import ModuleA
from .module_b import ModuleB
from .module_c import ModuleC

BRANCH = '261228_3M_19_wre_ibf_mgr'
BASE = '06d41cda2acbe81b0575537a2ac5c4f1e4c16e5c'
STAGES = ((0,1,2,3), (1,2,3), (1,2,3))


def configuration(saved=None):
    old = {} if saved is None else saved.get('innovation', {})
    if old and old.get('branch') != BRANCH and any(old['flags']):
        raise ValueError('Wrong innovation branch: '+str(old.get('branch')))
    result = dict(branch=BRANCH, base=BASE, names=BRANCH.split('_')[3:])
    for key, suffix, cast, default in [('flags','ENABLED',int,0), ('gain','GAIN',float,.1),
                                       ('stages','STAGES',lambda s: list(map(int,s.split(','))),None)]:
        values = []
        for i, legal in enumerate(STAGES):
            env = f'MODULE{i+1}_{suffix}'
            val = old[key][i] if old else (list(legal) if default is None else default)
            if env in os.environ:
                new = cast(os.environ[env])
                if saved is not None and new != val:
                    raise ValueError(f'{env} conflicts with checkpoint config: {val}')
                val = new
            if key=='flags' and val not in (0,1):
                raise ValueError(env)
            if key=='gain' and not 0 < val <= 1:
                raise ValueError(env)
            if key=='stages' and (not val or len(set(val))!=len(val) or not set(val)<=set(legal)):
                raise ValueError(f'{env} must use unique stages from {legal}')
            values.append(val)
        result[key] = values
    try:
        result['commit'] = subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,timeout=3).decode().strip()
    except (OSError,subprocess.SubprocessError):
        result['commit'] = 'unknown'
    return result


def attach(net, cfg):
    a,b,c = cfg['flags']
    ga,gb,gc = cfg['gain']
    sa,sb,sc = cfg['stages']
    if a:
        for levels in (net.layers,net.layers_up):
            for i in sa:
                for block in levels[i].blocks:
                    op = block.self_attention
                    op.mod_a = ModuleA(op.d_inner,ga)
    if b:
        net.mod_b = nn.ModuleDict({str(i): ModuleB(net.dims[-i],gb) for i in sb})
    if c:
        for i in sc:
            level = net.layers_up[i]
            level.mod_c = ModuleC(net.dims[-1-i],gc)
        net.shared_router = nn.Conv2d(3,3,1)
