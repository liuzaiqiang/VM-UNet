"""Low-memory Synapse volume counts and exact surface-metric cropping."""
import numpy as np


def case_counts(pred, gt, classes=9, slice_out=None):
    """Accumulate the full 3-D confusion matrix a slice at a time."""
    if pred.ndim != 3 or pred.shape != gt.shape:
        raise ValueError("Invalid Synapse volume shape")
    counts = np.zeros((classes, classes), dtype=np.int64)
    valid = np.arange(classes)
    for p, g in zip(pred, gt):
        if not np.isin(g, valid).all() or not np.isin(p, valid).all():
            raise ValueError("Invalid Synapse volume labels")
        joint = p.astype(np.int64) * classes + g.astype(np.int64)
        current=np.bincount(joint.ravel(), minlength=classes * classes).reshape(classes, classes)
        counts += current
        if slice_out is not None:slice_out.append(current.T)
    return counts


def author_case_dice(counts, organ):
    """Keep the original author convention, including empty-GT behavior."""
    p = int(counts[organ, :].sum())
    g = int(counts[:, organ].sum())
    if p and g:
        return 2.0 * int(counts[organ, organ]) / (p + g)
    return float(bool(p) and not g)


def crop_pair(p, g):
    """Crop to the joint foreground bounding box, retaining all surface voxels.

    MedPy uses a zero exterior for binary erosion and Euclidean grid distances;
    translating both masks into their joint box preserves those distances.
    Call only for nonempty masks. No foreground coordinate array is allocated.
    """
    roi = []
    for axis in range(p.ndim):
        other = tuple(i for i in range(p.ndim) if i != axis)
        occupied = np.flatnonzero(p.any(axis=other) | g.any(axis=other))
        if not occupied.size:
            raise ValueError("Cannot crop an empty foreground pair")
        roi.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    roi = tuple(roi)
    return p[roi].copy(), g[roi].copy()
