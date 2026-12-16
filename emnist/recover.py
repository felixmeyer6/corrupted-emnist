"""Find within-archive explanations for corrupt observations."""
import numpy as np
from scipy.special import log_ndtr
from .detect import first_indices, find_boxes, signatures


def pairs(q, b):
    # A linear fingerprint turns A+B=2Q into a sorted complement lookup.
    weights = np.random.default_rng(42).integers(1, 2**30, 1024).astype('float64')
    keys = (b @ weights).astype('int64')
    order = keys.argsort()
    sorted_keys = keys[order]
    result = np.full((len(q), 2), -1)
    for i, target in enumerate((2*q @ weights).astype('int64')):
        needed = target - keys
        loc = np.searchsorted(sorted_keys, needed).clip(max=len(b)-1)
        for j in np.flatnonzero(sorted_keys[loc] == needed):
            k = order[loc[j]]
            # Different images can share a fingerprint. Check every pixel.
            if np.array_equal(b[j] + b[k], 2*q[i]):
                result[i] = j, k
                break
    return result


def noisy_match(q, b, sigma=200):
    """Negative log likelihood, including probability mass at each clip limit."""
    mid = ((q > 0) & (q < 255)).astype('f')
    cost = (mid @ (b*b).T - 2*(mid*q) @ b.T) / (2*sigma**2)
    # Clipping maps an entire Gaussian tail to 0 or 255.
    tails = -log_ndtr(-np.arange(256, dtype='f')/sigma)
    u = b.astype('uint8')
    cost += (q == 0).astype('f') @ tails[u].T
    cost += (q == 255).astype('f') @ tails[255-u].T
    best = cost.argmin(1)
    two = np.partition(cost, 1, axis=1)[:, :2]
    return best, two[:, 1] - two[:, 0]


def uniform_match(q, b):
    # Start with the midpoint of the noise range, (5 + 94) / 2.
    centered = np.where(q == 255, 255, q - 49.5)
    closest = ((b*b).sum(1) - 2*centered @ b.T).argmin(1)
    for i, j in enumerate(closest):
        if not is_uniform(q[i], b[j]):
            # Reject candidates in chunks of pixels before a full verification.
            valid = np.arange(len(b))
            for part in np.array_split(np.arange(1024), 32):
                z = b[valid, part[0]:part[-1]+1]
                valid = valid[is_uniform(q[i, part], z)]
                if len(valid) < 10:
                    break
            closest[i] = next((k for k in valid if is_uniform(q[i], b[k])), -1)
    return closest


def is_uniform(q, b):
    return ((q <= b+94) & (q >= np.minimum(255, b+5))).all(-1)


def recover(x):
    labels = signatures(x)
    first, ids = first_indices(x, labels)
    boxes = find_boxes(x, ids)
    labels[list(boxes)] = 'box'
    labels = labels[first]
    base = ids[labels[ids] == 'ordinary']
    b = x[base].reshape(len(base), -1)
    sources = np.full((len(x), 2), -1)
    gap = np.full(len(x), np.nan)
    sources[base, 0] = base
    for i, j in boxes.items():
        sources[i, 0] = j
    lookup = {row.astype('uint8').tobytes(): i for i, row in zip(base, b)}
    for i in np.flatnonzero(labels == 'negative'):
        sources[i, 0] = lookup.get((255-x[i]).astype('uint8').tobytes(), -1)
    for kind in ['uniform', 'blend', 'gaussian']:
        ix = np.flatnonzero(labels == kind)
        if not len(ix):
            continue
        q = x[ix].reshape(len(ix), -1)
        if kind == 'uniform':
            j = uniform_match(q, b)
            sources[ix, 0] = np.where(j >= 0, base[j], -1)
        elif kind == 'blend':
            j = pairs(q, b)
            sources[ix] = np.where(j >= 0, base[j], -1)
        else:
            j, gap[ix] = noisy_match(q, b)
            sources[ix, 0] = base[j]
    return labels, first, base, sources[first], gap


def rebuild(x, labels, base, sources):
    """Preserve both components of blends via the source table. No imputed duplicates."""
    clean = x[base].astype('uint8')
    extra = []
    restored = {}
    for i in np.flatnonzero(labels == 'padded_negative'):
        r, c = np.where(x[i] > 0)
        region = np.s_[r.min():r.max()+1, c.min():c.max()+1]
        z = np.zeros((32, 32), dtype='uint8')
        z[region] = 255 - x[i][region]
        restored[i] = z
        extra.append(i)
    for i in np.flatnonzero((labels == 'negative') & (sources[:, 0] < 0)):
        restored[i] = (255-x[i]).astype('uint8')
        extra.append(i)
    if extra:
        clean = np.concatenate([clean, np.stack(list(restored.values()))])
    return clean, np.concatenate([base, np.asarray(extra, dtype=int)])
