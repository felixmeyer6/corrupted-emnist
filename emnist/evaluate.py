"""Controlled injections using only images from the supplied archive."""
from hashlib import blake2b
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .models import fit, score
from .recover import noisy_match, pairs, uniform_match
from .detect import find_boxes


def family(image):
    # Trim only outer zero rows/columns, preserving all internal spacing.
    r, c = np.where(image)
    if not len(r):
        return b''
    patch = image[r.min():r.max()+1, c.min():c.max()+1]
    return bytes(patch.shape) + blake2b(patch.tobytes(), digest_size=16).digest()


def experiment(x, base, seed=26):
    rng = np.random.default_rng(seed)
    keys = [family(row) for row in x]
    held = {keys[i] for i in rng.choice(base, 2400, replace=False)}
    pool = np.array([i for i, key in enumerate(keys) if key not in held])
    train = rng.choice(pool, 24000, replace=False)
    models = fit(x, train, seed)
    scores = score(models, x)
    controls = np.array([i for i in base if keys[i] in held])
    rng.shuffle(controls)
    n = 100
    ids = controls[:n]
    other = controls[n:2*n]
    ref = x[ids]
    box = ref.copy()
    for row in box:
        h, w = rng.integers(7, 15, 2)
        r, c = rng.integers([33-h, 33-w])
        row[r:r+h, c:c+w] = 255
    injected = {
        'negative': 255-ref,
        'box': box,
        'uniform': np.minimum(255, ref+rng.integers(5, 95, ref.shape)),
        'blend': (ref+x[other])/2,
        'gaussian': np.clip(ref+rng.normal(0, 200, ref.shape), 0, 255),
    }
    # The full reference bank contains each true source among competing images.
    b = x[base].reshape(len(base), -1)
    controls_score = scores[controls[2*n:2*n+2000]]
    rows = {}
    for kind, values in injected.items():
        q = values.astype('f')
        s = score(models, q)
        truth = np.r_[np.zeros(len(controls_score)), np.ones(n)]
        ranks = np.vstack([controls_score, s])
        metrics = {}
        for j, name in enumerate(['AE', 'IF']):
            metrics[name+'_AUC'] = roc_auc_score(truth, ranks[:, j])
            metrics[name+'_AP'] = average_precision_score(truth, ranks[:, j])
        flat = q.reshape(n, -1)
        if kind == 'negative':
            result = 255-q
        elif kind == 'box':
            combined = np.concatenate([x[base], q])
            hits = find_boxes(combined, np.arange(len(combined)))
            indices = np.array([hits.get(len(base)+i, -1) for i in range(n)])
            result = np.where((indices >= 0)[:, None, None], combined[indices], q)
            del combined
        elif kind == 'blend':
            found = pairs(flat, b)
            # Compare the recovered pair in the better of the two orders.
            pair = x[base[found]]
            pair[(found < 0).any(1)] = q[(found < 0).any(1), None]
            truth_pair = np.stack([ref, x[other]], axis=1)
            direct = ((pair-truth_pair)**2).mean((1, 2, 3))
            reverse = ((pair[:, ::-1]-truth_pair)**2).mean((1, 2, 3))
            error = np.minimum(direct, reverse)
        else:
            if kind == 'uniform':
                indices = uniform_match(flat, b)
            else:
                indices, _ = noisy_match(flat, b)
            result = np.where((indices >= 0)[:, None, None], x[base[indices]], q)
        if kind != 'blend':
            error = ((result-ref)**2).mean((1, 2))
        metrics['exact'] = (error == 0).mean()
        metrics['RMSE_in'] = np.sqrt(np.mean((q-ref)**2))
        metrics['RMSE_out'] = np.sqrt(error.mean())
        rows[kind] = {k: float(v) for k, v in metrics.items()}
    return scores, rows, models[-1], len(set(keys[i] for i in base))
