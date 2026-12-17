"""Corpus-level tests using pixel structure and repeated observations."""
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter


def load(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        raw = archive['all_imagesfinal']
    if raw.ndim != 3 or raw.shape[1:] != (32, 32) or not (0 <= raw.min() <= raw.max() <= 255):
        raise ValueError('Expected finite 32 × 32 images in [0,255]')
    return raw.astype(np.float32)


def signatures(x):
    labels = np.full(len(x), 'ordinary', dtype='<U16')
    for start in range(0, len(x), 2048):
        batch = x[start:start+2048]
        y = labels[start:start+2048]
        # Averaging two integer pixels can only give whole or half values.
        half = (batch != np.floor(batch)).any((1, 2))
        continuous = (2*batch != np.floor(2*batch)).any((1, 2))
        y[half] = 'blend'
        y[continuous] = 'gaussian'
        y[batch.min((1, 2)) == 5] = 'uniform'
        y[(batch[:, [0, -1]] == 255).all((1, 2))] = 'negative'
        # A second group has a dense 28-square interior with black padding.
        dense = (batch > 0).sum((1, 2))
        padded = (dense > 700) & (dense <= 784) & ~half
        y[padded] = 'padded_noise'
        y[padded & ((batch == 255).sum((1, 2)) > 400)] = 'padded_negative'
        # Set aside dense, low-contrast or purely binary outliers.
        dim = (dense > 400) & (batch[:, 4:].max((1, 2)) < 230) & ~half
        binary = ((batch == 0) | (batch == 255)).all((1, 2))
        y[dim | binary] = 'other'
        # Inside that group: one QR code and 256 tiles whose top rows are a bit header.
        y[binary] = 'qr'
        blocks = batch[:, 0:1, ::4].repeat(4, axis=2)
        y[dim & (batch[:, :4] == blocks).all((1, 2))] = 'tile'
    return labels


def first_indices(x, labels):
    # Ordinary candidates have integer pixels, so byte keys are lossless.
    lookup = {}
    first = np.arange(len(x))
    for i in np.flatnonzero(labels == 'ordinary'):
        first[i] = lookup.setdefault(x[i].astype('uint8').tobytes(), i)
    return first, np.array(list(lookup.values()))


def find_boxes(x, candidates):
    """Test a white plateau against other images, ignoring saturated pixels."""
    a = x[candidates].astype('uint8')
    possible = np.flatnonzero(minimum_filter(a, (1, 5, 5), mode='constant').max((1, 2)) == 255)
    b = a.reshape(len(a), -1).astype('f')
    q = b[possible]
    valid = (q < 255).astype('f')
    # Ignore white pixels and drop the query-only term in squared distance.
    dist = valid @ (b*b).T - 2*(valid*q) @ b.T
    dist[np.arange(len(q)), possible] = np.inf
    matches = {}
    for i, j in zip(possible, dist.argmin(1)):
        mask = a[i] != a[j]
        if not np.all(a[i][mask] == 255):
            continue
        r, c = np.where(mask)
        region = a[i, r.min():r.max()+1, c.min():c.max()+1]
        if min(region.shape) >= 5 and region.min() == 255:
            matches[candidates[i]] = candidates[j]
    # Sharp white rectangles can also occur without a matching source.
    for i in possible:
        jumps = sum((np.abs(np.diff(a[i].astype(int), axis=d)) >= 250).sum()
                    for d in (0, 1))
        if jumps >= 20:
            matches.setdefault(candidates[i], -1)
    return matches
