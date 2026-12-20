"""Author-provided ISIC two-way split; no random repartition or EMCAD manifests."""
import hashlib
from pathlib import Path

AUTHOR_PROTOCOL = "vmunet_author_train_val_shared_test"

def author_isic_root(data_root, dataset):
    names = {"isic17": "ISIC2017", "isic18": "ISIC2018"}
    root = Path(data_root)
    canonical = root / "isic" / "vmunet" / names[dataset]
    # The author's README uses isic17/isic18; config uses isic2017/isic2018.
    # Prefer the existing project convention and never silently use EMCAD target.
    if canonical.is_dir():
        return canonical
    candidates = [root / names[dataset].lower(), root / dataset]
    existing = [p for p in candidates if p.is_dir()]
    if len(existing) > 1:
        raise ValueError("Ambiguous author ISIC paths; set ISIC_ROOT explicitly")
    return existing[0] if existing else canonical

def load_author_pairs(root, split):
    root=Path(root)
    if split not in ("train","val"):
        raise ValueError("Author ISIC protocol uses train and val only")
    if (root/"test").exists() or (root/"split_summary.json").exists() or (root/"split_manifest.csv").exists():
        raise ValueError(f"Not a clean author two-way ISIC directory: {root}; supply the author archive, not EMCAD target")
    def index(folder, mask):
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing author ISIC directory: {folder}; download the pre-split archive linked in the original README")
        result={}
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in ((".png",) if mask else (".png",".jpg",".jpeg")):
                continue
            key=path.stem.lower()
            if mask and key.endswith("_segmentation"):
                key=key[:-13]
            if key in result:
                raise ValueError(f"Duplicate ISIC ID: {key} in {folder}")
            result[key]=path
        return result
    images=index(root/split/"images",False)
    masks=index(root/split/"masks",True)
    if not images or set(images)!=set(masks):
        raise ValueError(f"Missing or unmatched ISIC images/masks in {root/split}")
    ids=sorted(images)
    return ids,[(images[k],masks[k]) for k in ids]

def assert_disjoint(train_ids,val_ids):
    overlap=set(train_ids)&set(val_ids)
    if overlap:
        raise ValueError(f"Author ISIC train/val IDs overlap: {sorted(overlap)[:10]}")

def pair_digest(ids,pairs):
    """Fingerprint both membership and actual file bytes; independent of absolute root."""
    if len(ids)!=len(pairs):
        raise ValueError("Invalid ISIC pair list")
    h=hashlib.sha256()
    for key,pair in zip(ids,pairs):
        h.update(key.encode("utf-8")+b"\0")
        for path in pair:
            fhash=hashlib.sha256()
            with Path(path).open("rb") as f:
                for chunk in iter(lambda:f.read(1024*1024),b""):
                    fhash.update(chunk)
            h.update(fhash.digest())
    return h.hexdigest()
