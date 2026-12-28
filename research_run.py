"""VM-UNet 科研入口。网络、作者损失、优化器及学习率调度器沿用原实现。
Synapse 使用 18/12 病例；TopN 是共享测试集合上的监控，不是独立无偏测试。
ISIC 读取作者提供的预划分 train/val（约7:3）；验证及最终测试共用 val。
"""
import argparse
import csv
import hashlib
import gc
import json
import logging
import os
import faulthandler
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from scipy.ndimage import zoom
from medpy import metric
import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
from research_paths import PROJECT_ROOT, DATA_ROOT, PRETRAINED_WEIGHT
from research_synapse_metrics import case_counts, author_case_dice, crop_pair
from research_topn import admits, insert, better, validate_topn, evaluated_checkpoint_name
from research_colondb import (PROTOCOL as COLON_PROTOCOL, split_records, read_sample,
    selection_split, selection_value, binary_png)
from research_best import validate_best_dice_threshold, best_dice_eligible
from research_synapse_report import metric_means, format_metrics
from research_isic import AUTHOR_PROTOCOL, author_isic_root, load_author_pairs, pair_digest, assert_disjoint
from datasets.dataset import Synapse_dataset, RandomGenerator
from models.vmunet.vmunet import VMUNet
import utils
from models.vmunet.innovations.registry import configuration, attach

from research_synapse_visualization import CLASSES, COLOR_NAMES, save_emcad_slice, check_synapse_png

def resource_snapshot():
    """Diagnostic only: Linux RSS and PyTorch allocator values, no CUDA synchronization."""
    stats={}
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    k,v=line.split(":",1)
                    stats[k+"_mib"]=round(int(v.split()[0])/1024,1)
    except (OSError, ValueError, IndexError):
        pass
    if torch.cuda.is_available():
        stats.update(cuda_allocated_mib=round(torch.cuda.memory_allocated()/1024**2,1),
                     cuda_reserved_mib=round(torch.cuda.memory_reserved()/1024**2,1),
                     cuda_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/1024**2,1))
    return stats

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)

def save_state(path, state):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)

def row(path, values):
    path = Path(path)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(values))
        if not exists:
            w.writeheader()
        w.writerow(values)

def arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "val", "test"])
    p.add_argument("dataset", choices=["synapse", "isic17", "isic18", "colondb"])
    p.add_argument("--selection-metric", choices=["loss", "dice"], default=None)
    # 独立于 TopN 的 Best 权重保存门槛，单位为百分数；0 表示关闭门槛。
    p.add_argument("--best-dice-threshold", type=float, default=None)
    for name, typ, default in [
        ("seed", int, 42), ("batch-size", int, None), ("epochs", int, None),
        ("lr", float, None), ("eta-min", float, None), ("weight-decay", float, None),
        ("img-size", int, None), ("t-max", int, None), ("drop-path", float, .2),
        ("num-workers", int, 0), ("amp", int, 0), ("save-last", int, 1),
        ("top-n", int, 5), ("top-n-enabled", int, 0), ("top-n-threshold", float, None),
        ("top-n-loss-threshold", float, None),
        ("smoke", int, 0), ("max-train-batches", int, 2), ("max-eval-cases", int, 1),
        ("save-png", int, 1), ("save-probability", int, 0), ("pretrain", int, 1),
        ("data-root", Path, DATA_ROOT), ("pretrained-weight", Path, PRETRAINED_WEIGHT),
        ("output-root", Path, PROJECT_ROOT/"model_pth"), ("checkpoint", Path, None),
        ("isic-root", Path, None), ("root-path", Path, None), ("volume-path", Path, None),
        ("list-dir", Path, None), ("run-dir", Path, None), ("colon-root", Path, None),
        ("augmentation", int, None), ("threshold", float, None),
        ("pred-normalize", int, None)]:
        p.add_argument("--"+name, type=typ, default=default)
    return p

def resolve(a):
    saved = None
    syn = a.dataset == "synapse"
    colon = a.dataset == "colondb"
    if a.mode != "train":
        if not a.checkpoint or not a.checkpoint.is_file():
            raise FileNotFoundError("A valid --checkpoint is mandatory")
        a.checkpoint = a.checkpoint.resolve()
        # 权重旁必须有配置；不猜测历史权重的结构或输入分辨率。
        conf = a.checkpoint.parent / "config.json"
        if not conf.is_file():
            raise FileNotFoundError(f"Missing checkpoint training configuration: {conf}")
        saved = json.loads(conf.read_text(encoding="utf-8"))
        if saved["dataset"] != a.dataset:
            raise ValueError("Checkpoint dataset mismatch")
        for k in ("img_size", "drop_path", "seed", "batch_size", "epochs", "lr", "t_max", "eta_min", "weight_decay"):
            setattr(a, k, saved[k])
        a.checkpoint_selection_metric = saved.get("selection_metric", "loss")
        a.selection_metric = a.checkpoint_selection_metric
        # 旧版权重没有此配置，按历史无门槛策略恢复；测试不受门槛限制。
        a.best_dice_threshold = saved.get("best_dice_threshold", 0.0)
        if colon:
            if saved.get("protocol") != COLON_PROTOCOL:
                raise ValueError("Invalid ColonDB checkpoint protocol")
            if a.colon_root is None and saved.get("colon_root"):
                a.colon_root = Path(saved["colon_root"])
            for key in ("colon_train_sha256","colon_val_sha256","colon_test_sha256"):
                if not saved.get(key):
                    raise ValueError(f"Missing ColonDB split fingerprint: {key}")
            for k in ("augmentation","threshold","pred_normalize"):
                setattr(a,k,saved[k])
            # Existing weights remain valid; distinguish historical training loss from this evaluation loss.
            a.checkpoint_training_recipe = saved.get("training_recipe","legacy_emcad_style")
            a.checkpoint_training_settings = {k:saved[k] for k in ("scheduler","loss","scale_rates","scale_sizes","clip","train_scale") if k in saved}
        elif not syn:
            if saved.get("protocol") != AUTHOR_PROTOCOL:
                raise ValueError("ISIC checkpoint was not trained with the author train/val protocol; use its original commit or retrain. Refusing to silently change evaluation data.")
            if a.isic_root is None and saved.get("isic_root"):
                a.isic_root = Path(saved["isic_root"])
            for key in ("isic_train_sha256","isic_val_sha256"):
                if not saved.get(key):
                    raise ValueError(f"Missing ISIC checkpoint split fingerprint: {key}")
        a.saved_split_hashes = {k:v for k,v in saved.items() if k in ("isic_train_sha256","isic_val_sha256","train_list_sha256","test_list_sha256","colon_train_sha256","colon_val_sha256","colon_test_sha256")}
        if saved.get("smoke") and not a.smoke:
            raise ValueError("Smoke checkpoint requires --smoke 1; never use it for formal results")
    for k,v in dict(batch_size=8 if colon else 32,epochs=200 if colon else 300,
                    lr=.0001 if colon else .001,eta_min=.000001 if colon else .00001,
                    weight_decay=.0001 if colon else .01,selection_metric="dice" if colon else "loss",
                    best_dice_threshold=0.0 if colon else 75.0).items():
        if getattr(a,k) is None:
            setattr(a,k,v)
    validate_best_dice_threshold(a.best_dice_threshold)
    a.img_size = (352 if colon else 224 if syn else 256) if a.img_size is None else a.img_size
    a.t_max = (a.epochs if colon else 100 if syn else 50) if a.t_max is None else a.t_max
    if colon:
        for k,v in dict(augmentation=1,threshold=.5,pred_normalize=1).items():
            if getattr(a,k) is None:
                setattr(a,k,v)
        if not 0<a.threshold<1 or a.augmentation not in (0,1) or a.pred_normalize not in (0,1):
            raise ValueError("Invalid ColonDB options")
    if a.img_size < 32 or a.img_size % 32 or a.batch_size < 1 or a.epochs < 1 or a.t_max < 1 or a.num_workers < 0:
        raise ValueError("Invalid image size (must be multiple of 32), batch, epoch, T_max or workers")
    for k in ("amp", "save_last", "top_n_enabled", "smoke", "save_png", "save_probability", "pretrain"):
        if getattr(a, k) not in (0, 1):
            raise ValueError(f"{k} must be 0 or 1")
    if a.amp and not syn:
        raise ValueError("Author ISIC path does not use AMP; keep AMP=0")
    if not syn and a.top_n_enabled:
        raise ValueError("TopN is Synapse-only")
    if a.mode == "train":
        if a.selection_metric == "loss" and a.top_n_threshold is not None:
            raise ValueError("TOP_N_THRESHOLD is Dice-only; use TOP_N_LOSS_THRESHOLD for loss mode")
        if a.selection_metric == "dice" and a.top_n_loss_threshold is not None:
            raise ValueError("TOP_N_LOSS_THRESHOLD is loss-only; use TOP_N_THRESHOLD for dice mode")
        if a.selection_metric == "dice" and a.top_n_threshold is None:
            a.top_n_threshold = 80.0
        a.top_n_effective_threshold = a.top_n_loss_threshold if a.selection_metric == "loss" else a.top_n_threshold
        validate_topn(a.top_n, a.top_n_effective_threshold, a.selection_metric)
    else:
        a.top_n_effective_threshold = None
    if not 0 <= a.drop_path < 1 or a.lr <= 0 or a.eta_min < 0 or a.weight_decay < 0:
        raise ValueError("Invalid optimizer or drop path settings")
    a.data_root = a.data_root.expanduser().resolve()
    a.root_path = a.root_path or a.data_root/"Synapse/train_npz"
    a.volume_path = a.volume_path or a.data_root/"Synapse/test_vol_h5"
    if a.list_dir is None:
        # Author config uses lists_Synapse; official README also shows list_Synapse.
        primary = a.data_root/"Synapse/lists/lists_Synapse"
        alternate = a.data_root/"Synapse/lists/list_Synapse"
        a.list_dir = alternate if not primary.is_dir() and alternate.is_dir() else primary
    if colon:
        a.colon_root = (a.colon_root or a.data_root/"polyp/target/ColonDB").expanduser().resolve()
    elif not syn:
        a.isic_root = (a.isic_root or author_isic_root(a.data_root,a.dataset)).expanduser().resolve()
    a.png_gc_interval = int(os.environ.get("PNG_GC_INTERVAL", "25"))
    if a.png_gc_interval < 0:
        raise ValueError("PNG_GC_INTERVAL must be >= 0")
    if a.mode == "train" and a.pretrain and not a.pretrained_weight.is_file():
        raise FileNotFoundError(f"Missing VMamba-S checkpoint: {a.pretrained_weight}")
    a.innovation = configuration(saved)
    return a

def reserve(a):
    if a.run_dir:
        p = a.run_dir.resolve()
        if not p.is_dir() or any(p.iterdir()):
            raise RuntimeError("--run-dir must exist and be empty")
        return p
    root = a.output_root / ("SMOKE_TEST" if a.smoke else a.dataset)
    root = root / a.dataset if a.smoke else root
    root = root / a.innovation['branch'] / ("ABC_"+"".join(map(str,a.innovation['flags'])))
    base = root / f"img_{a.img_size}" / f"batch_{a.batch_size}" / f"epochs_{a.epochs}" / f"lr_{a.lr}" / f"tmax_{a.t_max}" / f"dp_{a.drop_path}" / f"selection_{a.selection_metric if a.mode == 'train' else a.checkpoint_selection_metric}" / f"seed_{a.seed}" / (a.mode+"_"+datetime.now().strftime("%Y%m%d%H%M%S"))
    i = 0
    while True:
        p = Path(str(base)+(f"_{i:02d}" if i else ""))
        try:
            p.mkdir(parents=True, exist_ok=False)
            return p
        except FileExistsError:
            i += 1

def synapse_data(a):
    def names(split):
        path = a.list_dir/(split+".txt")
        ids = path.read_text().split()
        if not ids or len(ids)!=len(set(ids)):
            raise ValueError(f"Empty/duplicate IDs: {path}")
        return ids
    tr, te = names("train"), names("test_vol")
    train_cases = {x.split("_slice")[0] for x in tr}
    if train_cases & set(te):
        raise ValueError("Synapse patient overlap")
    if len(train_cases)!=18 or len(te)!=12:
        raise ValueError(f"Expected 18/12 cases, got {len(train_cases)}/{len(te)}")
    for ids, directory, suffix in ((tr,a.root_path,".npz"), (te,a.volume_path,".npy.h5")):
        for x in ids:
            if not (directory/(x+suffix)).is_file():
                raise FileNotFoundError(directory/(x+suffix))
    train = Synapse_dataset(str(a.root_path), str(a.list_dir), "train",
                            transforms.Compose([RandomGenerator([a.img_size]*2)]))
    test = Synapse_dataset(str(a.volume_path), str(a.list_dir), "test_vol")
    return train, test, test, {"train_list_sha256":sha(a.list_dir/"train.txt"),"test_list_sha256":sha(a.list_dir/"test_vol.txt")}

class ISIC(Dataset):
    def __init__(self, a, split):
        self.ids,self.samples = load_author_pairs(a.isic_root,split)
        self.training = split=="train"
        self.size = a.img_size
        ops = [utils.myNormalize(a.dataset, train=self.training), utils.myToTensor()]
        if self.training:
            ops.extend([utils.myRandomHorizontalFlip(.5),utils.myRandomVerticalFlip(.5),utils.myRandomRotation(.5,[0,360])])
        ops.append(utils.myResize(self.size,self.size))
        self.transform=transforms.Compose(ops)
    def __len__(self):
        return len(self.ids)
    def __getitem__(self,i):
        ip,mp=self.samples[i]
        with Image.open(ip) as f:
            image=np.array(f.convert("RGB"))
        with Image.open(mp) as f:
            mask=np.array(f.convert("L"))
        if image.shape[:2]!=mask.shape or not np.isin(mask,[0,1,255]).all():
            raise ValueError(f"Invalid ISIC sample {ip}")
        if image.max()==image.min():
            raise ValueError(f"Constant image: {ip}")
        mask=(mask>0).astype(np.uint8)
        x,y=self.transform((image,mask[...,None].astype(np.float32)))
        if self.training:
            return x.float(),y.float()
        return x.float(),y.float(),image,mask,self.ids[i]

class ColonDB(Dataset):
    def __init__(self,a,records,split):
        self.ids,self.samples=records
        self.size=a.img_size
        self.training=split=="train"
        self.augment=self.training and bool(a.augmentation)
    def __len__(self):
        return len(self.ids)
    def __getitem__(self,i):
        x,y,im,gt=read_sample(self.samples[i],self.size,self.augment)
        x,y=torch.from_numpy(x),torch.from_numpy(y)
        return (x,y) if self.training else (x,y,im,gt,self.ids[i])

def datasets(a):
    if a.dataset=="synapse":
        return synapse_data(a)
    if a.dataset=="colondb":
        records,meta=split_records(a.colon_root)
        tr,va,te=(ColonDB(a,records[split],split) for split in ("train","val","test"))
        meta["paper_total_images"]=379
        meta["paper_split_ratio"]="80:10:10"
        meta["actual_split_counts"]=[len(tr),len(va),len(te)]
        if sum(meta["actual_split_counts"]) != 379:
            logging.getLogger("vmunet").warning("ColonDB total differs from EMCAD paper: %s",meta["actual_split_counts"])
        return tr,va,te,meta
    tr,va=(ISIC(a,s) for s in ("train","val"))
    assert_disjoint(tr.ids,va.ids)
    # Paper IV-A specifies counts; counts alone cannot establish archive identity.
    expected={"isic17":(1500,650),"isic18":(1886,808)}[a.dataset]
    count_match=(len(tr),len(va))==expected
    if not count_match:
        logging.getLogger("vmunet").warning(
            "ISIC split count differs from paper: actual=%s expected=%s; do not claim exact author split",
            (len(tr),len(va)),expected)
    # 原作者没有独立 test 文件夹；最终测试必须使用完全相同的 val。
    return tr,va,va,{"paper_train_count":expected[0],"paper_test_count":expected[1],"paper_split_count_match":count_match,"protocol":AUTHOR_PROTOCOL,"isic_train_sha256":pair_digest(tr.ids,tr.samples),"isic_val_sha256":pair_digest(va.ids,va.samples),"validation_split":"val","test_split":"val","validation_test_shared":True,"independent_test":False,"split_source":"author_prepartitioned_archive_user_supplied"}

def author_dice(p,g):
    # 严格保留原作者空掩膜约定，包括 pred非空/GT空返回1。
    if p.any() and g.any():
        return float(metric.binary.dc(p,g))
    return float(p.any() and not g.any())

def volume_prediction(model,image,size,confidence=None,gt=None):
    pred=np.zeros(image.shape,dtype=np.uint8)
    for i,im in enumerate(image):
        h,w=im.shape
        x=zoom(im,(size/h,size/w),order=3) if (h,w)!=(size,size) else im
        logits=model(torch.from_numpy(x.copy()).float()[None,None].cuda())
        out=logits.argmax(1)[0].cpu().numpy()
        pred[i]=zoom(out,(h/size,w/size),order=0) if (h,w)!=(size,size) else out
        if confidence is not None:
            conf=logits.softmax(1).amax(1)[0].cpu().numpy()
            if (h,w)!=(size,size):conf=zoom(conf,(h/size,w/size),order=0)
            confidence.add(pred[i],gt[i],conf)
    return pred

def overlay(im, mask, palette):
    im=im.astype(np.float32)
    if im.ndim==2:
        im=np.repeat(((im-im.min())/max(float(im.max()-im.min()),1e-8))[...,None]*255,3,axis=2)
    out=im.copy()
    for i,c in enumerate(palette,1):
        loc=mask==i
        out[loc]=.5*out[loc]+.5*np.array(colors.to_rgb(c))*255
    return np.clip(out,0,255).astype(np.uint8)

def export(p, name, image, gt, pred, a, probability=None):
    p.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(p/(name+".npz"),image=image,gt=gt,pred=pred)
    if probability is not None and a.save_probability:
        np.save(p/(name+"_probability.npy"),probability)
    if not a.save_png:
        return
    if image.ndim==3 and gt.ndim==3:
        # 主目录只保留与 EMCAD 同名、同渲染方式的论文叠加图和病例 NPZ。
        # 原始标签 PNG 是 0..8 的类别 ID，不是灰度强度；另存到诊断子目录，
        # 避免与 EMCAD 染色图混淆。无需再输出第二套自定义染色图。
        raw_dir = p / "raw_png"
        raw_dir.mkdir(exist_ok=True, parents=True)
        if a.case_log_enabled:
            logging.getLogger("vmunet").info("SYNAPSE_PNG_START case=%s slices=%d",name,len(gt))
        for i in range(len(gt)):
            if a.case_log_enabled and i and i%25==0:
                logging.getLogger("vmunet").info("SYNAPSE_PNG_PROGRESS case=%s slices=%d/%d",name,i,len(gt))
            save_emcad_slice(p, name, i, image[i], gt[i], pred[i])
            export_png(raw_dir, f"{name}_{i:04d}", image[i], gt[i], pred[i],
                       COLOR_NAMES, include_overlay=False)
            # Matplotlib figure/artist reference cycles can accumulate over thousands
            # of slices. Bounded collection does not touch predictions or metric logic.
            if a.png_gc_interval and (i+1)%a.png_gc_interval==0:
                gc.collect()
        if a.png_gc_interval:
            gc.collect()
    else:
        export_png(p,name,image,gt,pred,["red"],binary_display=a.dataset=="colondb")

def export_png(p,name,image,gt,pred,palette,include_overlay=True,binary_display=False):
    # 类别 ID 保持原值，便于后续逐像素分析；ISIC 原有输出不变。
    arrays = [("gt",gt),("pred",pred),("fp",(pred!=gt)&(pred>0)),("fn",(pred!=gt)&(gt>0))]
    if include_overlay:
        arrays.extend([("gt_overlay",overlay(image,gt,palette)),("pred_overlay",overlay(image,pred,palette))])
    for key,arr in arrays:
        if binary_display and key in ("gt","pred"):
            arr=binary_png(arr)
        elif arr.dtype==bool:
            arr=arr.astype(np.uint8)*255
        with Image.fromarray(arr.astype(np.uint8)) as png:
            png.save(p/(name+"_"+key+".png"))
    im=image
    if im.ndim==2:
        im=(im-im.min())/max(float(im.max()-im.min()),1e-8)*255
    with Image.fromarray(im.astype(np.uint8)) as png:
        png.save(p/(name+"_image.png"))

@torch.no_grad()
def evaluate(model,loader,a,criterion,full=False,output=None):
    model.eval()
    scores=[]; hd=[]; ious=[]; assds=[]; losses=[]; counts=np.zeros(4,dtype=np.int64)
    # 完整明细仅用于独立 Synapse 测试/验证；训练和 TopN 不额外计算背景距离或打印明细。
    detailed = a.dataset=="synapse" and full and output is not None and a.mode in ("test","val")
    class_rows = {c:[] for c in range(9)} if detailed else None
    case_report, organ_report = [], []
    case_details = []
    lesion_rows = []
    from research_diagnostics import Report, Confidence, surface_bundle
    dataset_name={"synapse":"Synapse","isic17":"ISIC2017","isic18":"ISIC2018","colondb":"ColonDB"}[a.dataset]
    research=Report(output,dataset_name,["background"]+(list(CLASSES) if a.dataset=="synapse" else ["lesion"])) if output is not None and full else None
    start=time.perf_counter()
    for i,item in enumerate(loader):
        if a.smoke and i>=a.max_eval_cases:
            break
        if a.dataset=="synapse":
            im=item["image"][0].numpy()
            gt=item["label"][0].numpy()
            name=item["case_name"][0]
            if im.ndim!=3 or im.shape!=gt.shape:
                raise ValueError(f"Invalid volume: {name}")
            evlog=logging.getLogger("vmunet")
            # 病例级诊断仅按需启用；关闭时不读取 /proc、不采样 CUDA、不逐病例计时。
            if a.case_log_enabled:
                case_start=time.perf_counter()
                evlog.info("SYNAPSE_CASE_START index=%d name=%s full=%s shape=%s resources=%s",i+1,name,full,im.shape,resource_snapshot())
            confidence=Confidence(9) if research is not None else None
            pred=volume_prediction(model,im,a.img_size,confidence,gt) if research is not None else volume_prediction(model,im,a.img_size)
            slice_matrices=[] if research is not None else None
            matrix=case_counts(pred,gt,slice_out=slice_matrices) if research is not None else case_counts(pred,gt)
            diag_rows=[]
            case=[]
            case_rows=[]
            labels = ["background"]+CLASSES if detailed else CLASSES
            for c,label in enumerate(labels,0 if detailed else 1):
                d=author_case_dice(matrix,c)
                if c != 0:
                    case.append(d)
                h=iou=assd=None
                surface_extra={}
                if full:
                    pcount=int(matrix[c,:].sum())
                    gcount=int(matrix[:,c].sum())
                    tp=int(matrix[c,c])
                    union=pcount+gcount-tp
                    iou=float(tp/union) if union else None
                    # Same author empty-mask convention; the joint ROI preserves grid distances.
                    h=0.0
                    if pcount and gcount:
                        if a.case_log_enabled:
                            evlog.info("SYNAPSE_DISTANCE_START case=%s organ=%s",name,label)
                        if research is not None and c!=0:
                            da,db,surface_extra=surface_bundle(pred==c,gt==c)
                            h=surface_extra["hd95_grid"]
                            assd=float(np.concatenate([da,db]).mean())
                            del da,db
                        else:
                            pp,gg=crop_pair(pred==c,gt==c)
                            h=float(metric.binary.hd95(pp,gg))
                            assd=float(metric.binary.assd(pp,gg))
                            del pp,gg
                        # The original distance path is now inside the conditional above.
                        # No second surface computation.
                        # Temporary masks have already been released.
                    # 背景仅作附加诊断；绝不纳入原作者8前景类的全局统计。
                    if c != 0:
                        hd.append(h)
                        if iou is not None: ious.append(iou)
                        if assd is not None: assds.append(assd)
                if research is not None and c!=0:
                    diag_rows.append(dict(dice=d,hd95=h,surface_diagnostics=surface_extra))
                if detailed:
                    detail={"dice":d,"hd95":h,"iou":iou,"assd_grid":assd,
                            "TP":tp,"TN":int(matrix.sum())-pcount-gcount+tp,
                            "FP":pcount-tp,"FN":gcount-tp}
                    class_rows[c].append(detail)
                    if c != 0:
                        case_rows.append(detail)
                    organ_report.append("SYNAPSE_CASE_CLASS case=%s class_id=%d class=%s %s" % (name,c,label,format_metrics(detail)))
                    case_details.append(dict(case=name,class_id=c,organ=label,**detail))
                # 保持既有 per_sample.csv 的96行前景器官协议，背景明细仅在日志呈现。
                if output and c != 0:
                    row(output/"per_sample.csv",{"case":name,"organ":label,"dice_author":d,"hd95_author":h,"iou":iou,"assd_grid":assd,
                        "TP":int(matrix[c,c]),"TN":int(matrix.sum()-matrix[c,:].sum()-matrix[:,c].sum()+matrix[c,c]),
                        "FP":int(matrix[c,:].sum()-matrix[c,c]),"FN":int(matrix[:,c].sum()-matrix[c,c])})
            if detailed:
                summary=metric_means(case_rows)
                case_report.append("SYNAPSE_CASE_METRICS index=%d case=%s foreground_classes=8 %s" % (i+1,name,format_metrics(summary)))
            if research is not None:research.add_case(name,pred,gt,diag_rows,(matrix.T,np.stack(slice_matrices)),confidence)
            scores.extend(case)
            if output:
                export(output/"predictions",name,im,gt,pred,a)
            del im,gt,pred,item,matrix
            if a.case_log_enabled:
                evlog.info("SYNAPSE_CASE_DONE index=%d name=%s dice=%.6f seconds=%.3f resources=%s",i+1,name,float(np.mean(case)),time.perf_counter()-case_start,resource_snapshot())
        else:
            x,y,im,gt,n=item
            colon=a.dataset=="colondb"
            if colon:
                logits=model.vmunet(x.cuda())
                prob=logits.sigmoid()
                losses.append(float(criterion(prob,y.cuda()).item()))
            else:
                prob=model(x.cuda())
                losses.append(float(criterion(prob,y.cuda()).item()))
            pred_small=prob[0,0].cpu().numpy()>=(a.threshold if colon else .5)
            true_small=y[0,0].numpy()>=.5
            counts += [(pred_small&true_small).sum(),(pred_small&~true_small).sum(),(~pred_small&true_small).sum(),(~pred_small&~true_small).sum()]
            gt=gt[0].numpy().astype(bool)
            if colon:
                raw_prob=F.interpolate(logits,size=gt.shape,mode="bilinear",align_corners=False).sigmoid()[0,0].cpu().numpy()
                prob_orig=(raw_prob-raw_prob.min())/(raw_prob.max()-raw_prob.min()+1e-8) if a.pred_normalize else raw_prob
            else:
                prob_orig=F.interpolate(prob,size=gt.shape,mode="bilinear",align_corners=False)[0,0].cpu().numpy()
                raw_prob=prob_orig
            pred=prob_orig>=(a.threshold if colon else .5)
            tp,fp,fn,tn=int((pred&gt).sum()),int((pred&~gt).sum()),int((~pred&gt).sum()),int((~pred&~gt).sum())
            d=(2*tp+1e-6)/(2*tp+fp+fn+1e-6) if colon else 2*tp/max(2*tp+fp+fn,1)
            scores.append(d)
            if colon:
                ious.append((tp+1e-6)/(tp+fp+fn+1e-6))
            if output:
                bundle=surface_bundle(pred,gt) if research is not None else None
                if research is not None:
                    hd95_value=bundle[2]["hd95_grid"] if bundle else None
                    assd_value=float(np.concatenate(bundle[:2]).mean()) if bundle else None
                else:
                    hd95_value=float(metric.binary.hd95(pred,gt)) if pred.any() and gt.any() else None
                    assd_value=float(metric.binary.assd(pred,gt)) if pred.any() and gt.any() else None
                record={"image":n[0],"dice":d,"iou":ious[-1] if colon else tp/max(tp+fp+fn,1),"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),"specificity":tn/max(tn+fp,1),"mae":float(np.abs(prob_orig-gt).mean()),"hd95_grid":hd95_value,"assd_grid":assd_value,"TP":tp,"TN":tn,"FP":fp,"FN":fn}
                if research is not None:
                    confidence=Confidence(2)
                    confidence.add(pred,gt,np.where(pred,raw_prob,1-raw_prob))
                    research.add_case(n[0],pred,gt,[dict(dice=d,hd95=hd95_value,surface_diagnostics=bundle[2] if bundle else {})],(np.array([[tn,fp],[fn,tp]],dtype=np.int64),None),confidence)
                row(output/"per_sample.csv",record)
                lesion_rows.append(record)
                export(output/"predictions",n[0],im[0].numpy(),gt.astype(np.uint8),pred.astype(np.uint8),a,raw_prob if colon else prob_orig)
    if not scores:
        raise RuntimeError("No evaluated samples")
    result={"dice":float(np.mean(scores)),"hd95":float(np.mean(hd)) if hd else None,"loss":float(np.mean(losses)) if losses else None,"seconds":time.perf_counter()-start}
    if a.dataset=="synapse":
        if len(scores)%8:
            raise RuntimeError("Incomplete foreground Dice rows")
        result.update(cases=len(scores)//8,organ_dice=np.asarray(scores,dtype=float).reshape(-1,8).mean(axis=0).tolist())
        if full:result.update(iou=float(np.mean(ious)) if ious else None,assd_grid=float(np.mean(assds)) if assds else None,iou_defined_count=len(ious),assd_defined_count=len(assds))
    if detailed:
        evlog=logging.getLogger("vmunet")
        report_lines = ["========== SYNAPSE TEST METRICS REPORT (background excluded from foreground mean; distances in grid units) ==========", "PART 1: PER CASE MEAN", *case_report, "PART 2: PER CASE PER ORGAN", *organ_report, "PART 3: PER ORGAN MEAN"]
        for c,label in enumerate(["background"]+CLASSES):
            items=class_rows[c]
            report_lines.append("SYNAPSE_CLASS_MEAN class_id=%d class=%s cases=%d iou_defined=%d assd_defined=%d %s" % (c,label,len(items),sum(r["iou"] is not None for r in items),sum(r["assd_grid"] is not None for r in items),format_metrics(metric_means(items))))
        for key in ("TP", "TN", "FP", "FN"):
            result[key] = sum(r[key] for c in range(1,9) for r in class_rows[c])
        report_lines.extend(["PART 4: OVERALL MEAN", "SYNAPSE_TEST_SUMMARY cases=%d foreground_classes=8 case_organ_pairs=%d iou_defined=%d assd_defined=%d %s seconds=%.4f" % (len(class_rows[1]),len(scores),len(ious),len(assds),format_metrics(result),result["seconds"]), "========== END SYNAPSE TEST METRICS REPORT =========="])
        result["case_class_metrics"] = case_details
        result["by_organ"] = {label:metric_means(class_rows[c]) for c,label in enumerate(["background"]+CLASSES)}
        evlog.info("\n%s", "\n".join(report_lines))
    if a.dataset!="synapse":
        tp,fp,fn,tn=map(int,counts)
        result.update(author_global_dice=2*tp/max(2*tp+fp+fn,1),author_global_iou=tp/max(tp+fp+fn,1),author_accuracy=(tp+tn)/max(tp+tn+fp+fn,1),author_sensitivity=tp/(tp+fn) if tp+fn else None,author_specificity=tn/(tn+fp) if tn+fp else None)
    if a.dataset=="colondb":
        result.update(iou=float(np.mean(ious)),images=len(scores))
        if output and lesion_rows:
            for key in ("hd95_grid","assd_grid","precision","recall","specificity","mae"):
                values=[r[key] for r in lesion_rows if r[key] is not None]
                result[key]=float(np.mean(values)) if values else None
                if key in ("hd95_grid","assd_grid"):
                    result[key+"_defined_count"]=len(values)
            result["hd95"]=result["hd95_grid"]
    if output and lesion_rows:
        result["original_grid_confusion"] = {key:sum(r[key] for r in lesion_rows) for key in ("TP","TN","FP","FN")}
        result["resized_grid_confusion"] = dict(TP=tp,TN=tn,FP=fp,FN=fn)
        lines = ["========== LESION TEST METRICS (original image grid) =========="]
        for record in lesion_rows:
            lines.append("CASE_TARGET target=lesion " + " ".join(f"{k}={v}" for k,v in record.items()))
        lines.append("LESION_TOTAL " + " ".join(f"{k}={v}" for k,v in result["original_grid_confusion"].items()))
        lines.append("RESIZED_GRID_TOTAL " + " ".join(f"{k}={v}" for k,v in result["resized_grid_confusion"].items()))
        logging.getLogger("vmunet").info("\n%s", "\n".join(lines))
    if output:
        atomic_json(output/"metrics.json",result)
        if research is not None:research.finish()
    return result

def load_author_pretrain(model,path,log):
    """一次读取权重，严格沿用作者 encoder/decoder 名称映射，不静默忽略尺寸错误。"""
    raw=torch.load(path,map_location="cpu")["model"]
    target=model.vmunet.state_dict()
    decoder={}
    for k,v in raw.items():
        for stage in range(4):
            old=f"layers.{stage}."
            if old in k:
                decoder[k.replace(old,f"layers_up.{3-stage}.")]=v
                break
    loaded=set()
    for label,source in (("encoder",raw),("decoder",decoder)):
        matched={k:v for k,v in source.items() if k in target}
        mismatches=[(k,tuple(v.shape),tuple(target[k].shape)) for k,v in matched.items() if v.shape!=target[k].shape]
        log.info("PRETRAIN %s matched=%s unexpected=%s mismatches=%s",label,sorted(matched),sorted(set(source)-set(matched)),mismatches)
        if mismatches or not matched:
            raise RuntimeError(f"Invalid {label} pretrained mapping: {mismatches}")
        target.update(matched)
        loaded.update(matched)
    model.vmunet.load_state_dict(target,strict=True)
    parameters=dict(model.vmunet.named_parameters())
    n=sum(v.numel() for k,v in parameters.items() if k in loaded)
    total=sum(v.numel() for v in parameters.values())
    log.info("PRETRAIN randomly initialized or nonloaded parameters=%s, parameter element coverage=%d/%d (%.4f%%)",sorted(set(parameters)-loaded),n,total,100*n/total)

def load_strict(model, path):
    """Accept historical THOP scalar counters only. Never relax model-key matching."""
    state = torch.load(path, map_location="cpu")
    expected = model.state_dict()
    valid = {((k+".") if k else "")+counter for k,_ in model.named_modules()
             for counter in ("total_ops","total_params")}
    for key in (state.keys()-expected.keys()) & valid:
        if isinstance(state[key],torch.Tensor) and state[key].shape == (1,):
            del state[key]
    model.load_state_dict(state,strict=True)


def main():
    a=resolve(arg_parser().parse_args())
    # 正式训练默认精简日志；故障排查可用环境变量显式打开细粒度诊断。
    # 独立测试保留病例进度（含距离指标及可能较慢的 PNG 导出）。
    a.batch_log_interval=int(os.environ.get("BATCH_LOG_INTERVAL","0"))
    a.case_log_enabled=int(os.environ.get("CASE_LOG_ENABLED","0" if a.mode=="train" else "1"))
    if a.batch_log_interval<0:
        raise ValueError("BATCH_LOG_INTERVAL must be >= 0 (0 disables batch diagnostics)")
    if a.case_log_enabled not in (0,1):
        raise ValueError("CASE_LOG_ENABLED must be 0 or 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for VM-UNet selective scan")
    utils.set_seed(a.seed)
    run=reserve(a)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=[logging.FileHandler(run/"run.log",encoding="utf-8"),logging.StreamHandler()])
    log=logging.getLogger("vmunet")
    if a.dataset=="synapse" and a.mode!="train" and a.save_png:
        check_synapse_png()
        log.info("SYNAPSE_PNG_PREFLIGHT PASS")
    (run/"run.pid").write_text(str(os.getpid())+"\n")
    tr,va,te,metadata=datasets(a)
    for k,v in getattr(a,"saved_split_hashes",{}).items():
        if metadata.get(k)!=v:
            raise RuntimeError(f"Checkpoint split mismatch: {k}")
    cfg=vars(a).copy()
    cfg.update(metadata,train_count=len(tr),val_count=len(va),test_count=len(te),python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),conda=os.environ.get("CONDA_PREFIX"),classes=CLASSES if a.dataset=="synapse" else ["lesion"],depths=[2,2,2,2],depths_decoder=[2,2,2,1],optimizer="AdamW",scheduler="CosineAnnealingLR",selection_split=selection_split(a.dataset,a.selection_metric if a.mode=="train" else a.checkpoint_selection_metric),selection_direction="min" if (a.selection_metric if a.mode=="train" else a.checkpoint_selection_metric)=="loss" else "max",selection_dice_definition="author_case_organ_mean" if a.dataset=="synapse" else "author_global_resized_confusion_dice",selection_uses_test_vol=(a.dataset=="synapse" and (a.selection_metric if a.mode=="train" else a.checkpoint_selection_metric)=="dice"))
    if a.dataset=="colondb":
        cfg.update(training_recipe="vmunet_native_binary_fixed_scale" if a.mode=="train" else a.checkpoint_training_recipe,
                   selection_dice_definition="original_grid_macro_dice",loss="BCE+Dice",
                   probability_normalize=a.pred_normalize)
        if a.mode=="train":
            cfg["train_scale"]=1.0
        else:
            cfg["scheduler"]=a.checkpoint_training_settings.get("scheduler","unknown")
            cfg["evaluation_loss"]="BCE+Dice"
    if a.mode=="train":
        cfg["validation_interval_epochs"]=1
        cfg["validation_split"]="test_vol" if a.dataset=="synapse" else "val"
        cfg["validation_full_synapse_metrics"]=False
        if a.dataset=="synapse":
            cfg["synapse_epoch_metrics"]="dice_only"
            cfg["synapse_full_metrics_policy"]="topn_best_last_checkpoint_only"
    if a.mode=="train" and a.pretrain:
        cfg["pretrained_sha256"]=sha(a.pretrained_weight)
    if a.checkpoint:
        cfg["checkpoint_sha256"]=sha(a.checkpoint)
    atomic_json(run/"config.json",cfg)
    log.info("CONFIG %s",json.dumps(cfg,default=str,ensure_ascii=False))
    if a.dataset in ("isic17","isic18"):
        log.warning("ISIC author protocol: validation and final test share val; train=%d val/test=%d; root=%s; not an independent test",len(tr),len(va),a.isic_root)
    if cfg["selection_uses_test_vol"]:
        log.warning("Synapse Dice selection uses the shared 12-case test_vol; selected result is not an independent unbiased test estimate")
    model=VMUNet(input_channels=3,num_classes=9 if a.dataset=="synapse" else 1,depths=[2,2,2,2],depths_decoder=[2,2,2,1],drop_path_rate=a.drop_path,load_ckpt_path=str(a.pretrained_weight) if a.mode=="train" and a.pretrain else None)
    if a.mode=="train" and a.pretrain:
        log.info("Loading pretrained %s SHA256=%s",a.pretrained_weight,cfg["pretrained_sha256"])
        load_author_pretrain(model,a.pretrained_weight,log)
        log.info("Pretrained load completed without exception")
    attach(model.vmunet,a.innovation)
    cfg.update(output_dir=str(run),parameters=sum(p.numel() for p in model.parameters()))
    atomic_json(run/"config.json",cfg)
    model=model.cuda()
    log.info("MODEL %s",model)
    log.info("PARAMS total=%d trainable=%d",sum(p.numel() for p in model.parameters()),sum(p.numel() for p in model.parameters() if p.requires_grad))
    model.eval()
    with torch.no_grad():
        original_buffers = set(dict(model.named_buffers()))
        try:
            utils.cal_params_flops(model,a.img_size,log)
        finally:
            # Some THOP versions leave profiling counters on unrecognised layers.
            for prefix, module in model.named_modules():
                for counter in ("total_ops","total_params"):
                    key = (prefix+"." if prefix else "")+counter
                    if counter in module._buffers and key not in original_buffers:
                        delattr(module,counter)
    criterion=utils.CeDiceLoss(9,[1,1]) if a.dataset=="synapse" else utils.BceDiceLoss(1,1)
    loader=lambda ds,b,shuffle: DataLoader(ds,batch_size=b,shuffle=shuffle,num_workers=a.num_workers,pin_memory=True)
    vl=loader(va,1,False)
    tl=vl if te is va else loader(te,1,False)
    if a.mode!="train":
        load_strict(model,a.checkpoint)
        log.info("Strict checkpoint loaded: %s",a.checkpoint)
        log.info("Evaluation %s",evaluate(model,vl if a.mode=="val" else tl,a,criterion,True,run))
        return
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.t_max,eta_min=a.eta_min)
    scaler=torch.cuda.amp.GradScaler(enabled=bool(a.amp))
    train_loader=loader(tr,a.batch_size,True)
    # best 记录全部轮次的历史最优值，即使该值尚未达到权重保存门槛。
    best=None; best_epoch=None; best_saved=False; board=[]
    best_name=None
    batch_log_interval=a.batch_log_interval
    log.info("TRAIN_DIAGNOSTICS pid=%d batch_log_interval=%d case_log_enabled=%d resources=%s",os.getpid(),batch_log_interval,a.case_log_enabled,resource_snapshot())
    for epoch in range(1,(1 if a.smoke else a.epochs)+1):
        model.train()
        start=time.perf_counter(); losses=[]
        lr=optimizer.param_groups[0]["lr"]
        log.info("TRAIN_EPOCH_START epoch=%d batches=%d",epoch,len(train_loader))
        for i,item in enumerate(train_loader):
            if a.smoke and i>=a.max_train_batches:
                break
            trace_batch=batch_log_interval>0 and i%batch_log_interval==0
            if trace_batch:
                batch_start=time.perf_counter()
                log.info("TRAIN_BATCH_START epoch=%d iter=%d resources=%s",epoch,i,resource_snapshot())
            x,y=(item["image"],item["label"]) if a.dataset=="synapse" else item
            x,y=x.cuda().float(),y.cuda().float()
            if a.dataset=="synapse" and not ((y>=0)&(y<=8)&(y==y.round())).all():
                raise ValueError("Illegal Synapse training labels")
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=bool(a.amp)):
                out=model(x); loss=criterion(out,y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            if a.smoke:
                scaler.unscale_(optimizer)
                grads=[(k,p) for k,p in model.named_parameters() if p.grad is not None]
                if not grads or any(not torch.isfinite(p.grad).all() for _,p in grads):
                    raise FloatingPointError("Missing or nonfinite smoke gradients")
                key,p=next(((k,p) for k,p in grads if p.grad.abs().max()>0),("",None))
                if p is None: raise RuntimeError("All smoke gradients zero")
                before=p.detach().clone()
            scaler.step(optimizer); scaler.update()
            if a.smoke:
                if torch.equal(before,p.detach()):
                    raise RuntimeError(f"Smoke parameter failed to update: {key}")
                log.info("SMOKE gradient and parameter update verified for %s",key)
            batch_loss=loss.item()
            losses.append(batch_loss)
            if trace_batch:
                log.info("TRAIN_BATCH_DONE epoch=%d iter=%d loss=%.6f lr=%g seconds=%.3f resources=%s",epoch,i,batch_loss,lr,time.perf_counter()-batch_start,resource_snapshot())
            # Do not retain the last batch's input/output/graph across evaluation.
            del x,y,out,loss,item
        if not losses:
            raise RuntimeError("No training batches")
        scheduler.step()
        loss=float(np.mean(losses))
        elapsed=time.perf_counter()-start
        # 轮次摘要仅记录训练指标和耗时，不重置或查询峰值显存。
        row(run/"train_history.csv",{"epoch":epoch,"loss":loss,"lr":lr,"seconds":elapsed})
        log.info("epoch=%d loss=%.6f lr=%g time=%.2fs",epoch,loss,lr,elapsed)
        syn=a.dataset=="synapse"
        mode=a.selection_metric
        split=selection_split(a.dataset,mode)
        # 每个 epoch 无条件评价，与 Best 指标及 TopN 开关无关。
        # Synapse 常规评价只计算 Dice，避免每轮三维距离计算；ISIC 保持原逻辑。
        # 仅 TopN 候选再做完整评价（与 EMCAD 两阶段机制一致）。
        if syn:
            log.info("SYNAPSE_DICE_START epoch=%d cases=%d",epoch,min(len(vl),a.max_eval_cases) if a.smoke else len(vl))
        val=evaluate(model,vl,a,criterion,full=False)
        from research_diagnostics import append_epoch
        if syn:
            append_epoch(run,epoch,CLASSES,val["organ_dice"],scope=split)
        else:
            append_epoch(run,epoch,["lesion_original_macro","lesion_author_global"],[val["dice"],val["author_global_dice"]],scope=split)
        if syn:
            log.info("SYNAPSE_DICE_RESULT epoch=%d dice=%.6f dice_percent=%.4f seconds=%.4f",epoch,val["dice"],100*val["dice"],val["seconds"])
            row(run/"synapse_evaluation_timing.csv",{"epoch":epoch,"phase":"dice_only","seconds":val["seconds"]})
        select=selection_value(a.dataset,mode,loss,val)
        candidate=syn and a.top_n_enabled and admits(select,board,a.top_n,a.top_n_effective_threshold,mode)
        full=None
        if candidate:
            log.info("SYNAPSE_TOPN_FULL_START epoch=%d metric=%s rank_value=%.10g",epoch,mode,select)
            full=evaluate(model,vl,a,criterion,full=True)
            row(run/"synapse_evaluation_timing.csv",{"epoch":epoch,"phase":"full_metrics","seconds":full["seconds"]})
            log.info("SYNAPSE_TOPN_FULL_RESULT epoch=%d seconds=%.4f rank_dice=%.6f metrics=%s",epoch,full["seconds"],val["dice"],full)
            if full["hd95"] is None:
                raise RuntimeError("Missing full Synapse HD95 for candidate")
            name=evaluated_checkpoint_name(epoch,full,smoke=bool(a.smoke))
            save_state(run/name,model.state_dict())
            entry={"epoch":epoch,"selection_metric":mode,"selection_value":select,"selection_split":split,"train_loss":loss,"dice":full["dice"],"hd95":full["hd95"],"iou":full["iou"],"assd_grid":full["assd_grid"],"checkpoint":name,"evaluation_split":"test_vol"}
            board,removed=insert(board,entry,a.top_n,mode)
            atomic_json(run/"synapse_topn.json",board)
            row(run/"synapse_topn_history.csv",entry)
            for old in removed:
                (run/old["checkpoint"]).unlink()
            log.info("TOPN metric=%s direction=%s entry=%s",mode,"min" if mode=="loss" else "max",entry)
        # 每轮常规 Dice 耗时及指标独立于 TopN 全指标耗时；其余列保留原 CSV 格式。
        report=val
        fields=("dice","hd95","loss","seconds","iou","assd_grid","iou_defined_count","assd_defined_count","author_global_dice","author_global_iou","author_accuracy","author_sensitivity","author_specificity")
        row(run/"validation_history.csv",{"epoch":epoch,"split":"test_vol" if syn else "val",**{k:report.get(k) for k in fields}})
        # Synapse 已通过 SYNAPSE_DICE_RESULT 记录本轮 Dice 与耗时，避免重复 EVAL。
        # ISIC 没有专用 Dice 日志，仍保留完整 EVAL。
        if not syn:
            log.info("EVAL epoch=%d %s",epoch,report)
        # 先独立维护历史最优值，再决定是否保存 Best。TopN 不读取 Best 门槛。
        if better(select,best,mode):
            best=select
            best_epoch=epoch
            if best_dice_eligible(select,mode,a.best_dice_threshold):
                if syn and not a.smoke:
                    if full is None:
                        full=evaluate(model,vl,a,criterion,full=True)
                    name_best=evaluated_checkpoint_name(epoch,full,prefix="best")
                else:
                    name_best="best.pth"
                save_state(run/name_best,model.state_dict())
                previous_best=best_name
                best_name=name_best
                best_saved=True
                best_record={"epoch":epoch,"selection_metric":mode,"selection_value":best,"selection_split":split,"direction":"min" if mode=="loss" else "max","train_loss":loss,"dice":report.get("dice") if report else None,"author_global_dice":report.get("author_global_dice") if report else None,"best_dice_threshold":a.best_dice_threshold}
                if syn:
                    best_record.update(checkpoint=best_name,full_metrics=full)
                atomic_json(run/"best.json",best_record)
                if syn and previous_best and previous_best!=best_name:
                    (run/previous_best).unlink()
                log.info("BEST updated epoch=%d metric=%s split=%s value=%.10g",epoch,mode,split,best)
            else:
                log.info("BEST skipped epoch=%d dice_percent=%.6f threshold=%.6g (requires strictly greater; historical best updated)",epoch,100*best,a.best_dice_threshold)
        log.info("SELECTION epoch=%d metric=%s split=%s value=%.10g best=%.10g",epoch,mode,split,select,best)
    # 即使没有保存任何 Best 权重，也持久化全部轮次的历史最优结果。
    atomic_json(run/"best_observed.json",{"epoch":best_epoch,"selection_metric":mode,"selection_split":split,"selection_value":best,"best_dice_threshold":a.best_dice_threshold,"best_checkpoint_saved":best_saved})
    if not best_saved:
        log.warning("BEST not saved: historical_best_epoch=%s metric=%s value=%s threshold_percent=%g; no best.pth generated",best_epoch,mode,best,a.best_dice_threshold)
    # Only save the final epoch once, after successful completion of the training loop.
    # This must precede loading best.pth, otherwise last.pth would contain the best epoch.
    if a.save_last == 1:
        if a.dataset=="synapse" and not a.smoke:
            if full is None:
                full=evaluate(model,vl,a,criterion,full=True)
            last_name=evaluated_checkpoint_name(epoch,full,prefix="last")
        else:
            last_name="last.pth"
        save_state(run/last_name,model.state_dict())
        if a.dataset=="synapse":
            atomic_json(run/"last.json",dict(checkpoint=last_name,epoch=epoch,full_metrics=full))
        log.info("LAST checkpoint saved once: epoch=%d path=%s", epoch, run/last_name)
    else:
        log.info("LAST checkpoint disabled: SAVE_LAST=0")
    # Synapse training and standalone testing are separate tasks.
    # Keep in-training monitoring and checkpoint selection unchanged.
    if a.dataset == "synapse":
        if best_saved:
            log.info("TRAIN COMPLETE: Synapse final automatic test disabled; checkpoint=%s; use sh/start_test_synapse.sh for standalone testing", (run/best_name).resolve())
        else:
            log.info("TRAIN COMPLETE: Synapse final automatic test disabled; no best.pth met the saving policy; see best_observed.json")
        return
    if a.dataset == "colondb":
        log.info("TRAIN COMPLETE: ColonDB independent test reserved for explicit start_test_colondb.sh; best=%s",best_name)
        return
    # ISIC2017/2018 follow the author: automatic testing on the same val loader.
    # 无合格 Best 时正常结束，不自动以 last 或 TopN 替代，也不加载不存在的文件。
    if not best_saved:
        log.info("TRAIN COMPLETE: ISIC automatic final test skipped because no best.pth met the saving policy; see best_observed.json")
        return
    load_strict(model,run/"best.pth")
    log.info("Strict best checkpoint reload successful: %s", (run/"best.pth").resolve())
    log.info("FINAL %s",evaluate(model,tl,a,criterion,True,run))

if __name__=="__main__":
    faulthandler.enable()
    try:
        main()
    except Exception:
        logging.getLogger("vmunet").exception("RUN_FAILED")
        raise
    finally:
        logging.shutdown()
        gc.collect()
