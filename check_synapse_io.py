"""Exercise the real Synapse IO and plotting paths on synthetic data without training."""
import gc, tempfile, os
from pathlib import Path
import h5py
import numpy as np
from datasets.dataset import Synapse_dataset
from research_synapse_visualization import check_synapse_png, plt
from research_topn import admits, insert

with tempfile.TemporaryDirectory() as directory:
    root=Path(directory)
    for split in ('train','test_vol'):
        (root/(split+'.txt')).write_text('case0001\n')
    z=np.zeros((2,32,32),dtype=np.uint8)
    np.savez(root/'case0001.npz',image=z[0],label=z[0])
    with h5py.File(root/'case0001.npy.h5','w') as f:
        f['image']=z
        f['label']=z
    datasets=[Synapse_dataset(base_dir=directory,list_dir=directory,split=s) for s in ('train','test_vol')]
    check_synapse_png()
    def count():
        return len(os.listdir('/proc/self/fd')) if Path('/proc/self/fd').exists() else None
    before=count()
    for i in range(200):
        for ds in datasets:
            assert ds[0]['label'].shape[-2:]==(32,32)
        if i%20==0:
            check_synapse_png()
            gc.collect()
            assert not plt.get_fignums()
    print('descriptors',before,count())
    assert count()==before
for metric,values in [('dice',[.8,.83,.81,.9]),('loss',[.4,.3,.1,.35])]:
    board=[]
    for i,v in enumerate(values):
        if admits(v,board,2,None,metric):
            board,_=insert(board,dict(epoch=i,selection_value=v),2,metric)
    assert [r['selection_value'] for r in board]==sorted(values,reverse=metric=='dice')[:2]
    assert not admits(board[-1]['selection_value'],board,2,None,metric)
assert admits(.8,[],5,80) and not admits(.799,[],5,80)
print('resource and Top-N checks PASS')
