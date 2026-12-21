"""ColonDB independent train/val/test protocol, shared EMCAD pre-split assets."""
import math
import random
from pathlib import Path
from research_isic import pair_digest
from research_topn import selection_split as original_split, selection_value as original_value

PROTOCOL = "colondb_emcad_presplit_v1"
SPLITS = ("train", "val", "test")
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def load_pairs(root, split):
    if split not in SPLITS:
        raise ValueError("Invalid ColonDB split")
    def index(folder):
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing ColonDB folder: {folder}")
        result = {}
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in EXTS:
                key = p.stem.casefold()
                if key in result:
                    raise ValueError(f"Duplicate ColonDB ID: {key} in {folder}")
                result[key] = p
        return result
    root = Path(root) / split
    images, masks = index(root / "images"), index(root / "masks")
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Empty or unpaired ColonDB images/masks: {root}")
    ids = sorted(images)
    return ids, [(images[k], masks[k]) for k in ids]

def split_records(root):
    records = {s: load_pairs(root, s) for s in SPLITS}
    seen = set()
    import hashlib
    seen_image_hashes = {}
    for split, (ids, pairs) in records.items():
        if seen.intersection(ids):
            raise ValueError(f"ColonDB split ID overlap: {split}")
        seen.update(ids)
        for image, _ in pairs:
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            previous = seen_image_hashes.setdefault(digest, split)
            if previous != split:
                raise ValueError(f"Exact image duplicate across ColonDB splits: {image}")
    meta = {"protocol": PROTOCOL, "validation_split": "val", "test_split": "test",
            "independent_test": True, "validation_test_shared": False,
            "split_source": "existing_emcad_polyp_target"}
    for split, (ids, pairs) in records.items():
        meta[f"colon_{split}_sha256"] = pair_digest(ids, pairs)
    return records, meta

def scale_sizes(size, rates):
    if not rates or any(not math.isfinite(r) or r <= 0 for r in rates):
        raise ValueError("SCALE_RATES must be positive finite values")
    sizes = [int(round(size*r/32)*32) for r in rates]
    if min(sizes) < 32:
        raise ValueError("Every multiscale size must be >=32")
    return sizes

def selection_split(dataset, metric):
    return "val" if dataset == "colondb" else original_split(dataset, metric)

def selection_value(dataset, metric, train_loss, val):
    if dataset == "colondb":
        from research_topn import valid_value
        value = val[metric]
        if not valid_value(value, metric):
            raise ValueError("Invalid ColonDB validation metric")
        return value
    return original_value(dataset, metric, train_loss, val)

def read_sample(pair, size, augment=False):
    """PIL/NumPy only; shared geometric augmentation, nearest mask resize."""
    import numpy as np
    from PIL import Image
    with Image.open(pair[0]) as f:
        image = f.convert("RGB")
    with Image.open(pair[1]) as f:
        mask = f.convert("L")
    original, gt = np.array(image), np.array(mask)
    if image.size != mask.size or not np.isin(gt, [0,1,255]).all():
        raise ValueError(f"Invalid binary ColonDB image/mask: {pair}")
    mask = Image.fromarray((gt > 0).astype(np.uint8)*255)
    if augment:
        if random.random() < .5:
            image, mask = image.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < .5:
            image, mask = image.transpose(Image.FLIP_TOP_BOTTOM), mask.transpose(Image.FLIP_TOP_BOTTOM)
        if random.random() < .5:
            angle = random.uniform(-90, 90)
            image, mask = image.rotate(angle, Image.BILINEAR), mask.rotate(angle, Image.NEAREST)
    x = np.array(image.resize((size,size), Image.BILINEAR), dtype=np.float32)/255.
    x = (x-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
    y = (np.array(mask.resize((size,size), Image.NEAREST))>0).astype(np.float32)
    return x.transpose(2,0,1).copy(), y[None].copy(), original, (gt>0).astype(np.uint8)

def structure_loss(logits, mask):
    """EMCAD weighted BCE + weighted IoU, one VM-UNet logit head (no invented deep supervision)."""
    import torch
    import torch.nn.functional as F
    logits, mask = logits.float(), mask.float()
    w = 1+5*(F.avg_pool2d(mask,31,1,15)-mask).abs()
    bce = (w*F.binary_cross_entropy_with_logits(logits,mask,reduction="none")).sum((2,3))/w.sum((2,3))
    p = logits.sigmoid()
    inter = (p*mask*w).sum((2,3))
    union = ((p+mask)*w).sum((2,3))
    return (bce+1-(inter+1)/(union-inter+1)).mean()

def train_batches(loader, a):
    """One optimizer update per scale, same original batch; no extra data split."""
    import torch.nn.functional as F
    sizes = scale_sizes(a.img_size, a.scale_rates)
    for i, (x,y) in enumerate(loader):
        if a.smoke and i>=a.max_train_batches:
            break
        x,y=x.cuda().float(),y.cuda().float()
        for size in sizes:
            if size==a.img_size:
                yield x,y
            else:
                yield (F.interpolate(x, size=(size,size),mode="bilinear",align_corners=True),
                       F.interpolate(y, size=(size,size),mode="nearest"))
