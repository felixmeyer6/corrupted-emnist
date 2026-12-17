"""Controlled injections using only images from the supplied archive."""
from hashlib import blake2b
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from .models import METHODS, fit, score
from .recover import noisy_match, pairs, uniform_match
from .detect import find_boxes


def family(image):
    # Trim only outer zero rows/columns, preserving all internal spacing.
    r, c = np.where(image)
    if not len(r):
        return b''
    patch = image[r.min():r.max()+1, c.min():c.max()+1]
    return bytes(patch.shape) + blake2b(patch.tobytes(), digest_size=16).digest()


def split(keys, base, n=100):
    rng = np.random.default_rng(2107)
    # One row per test family. Exclude all shifted copies from training.
    unique = {}
    for i in rng.permutation(base):
        unique.setdefault(keys[i], i)
    # Each split needs n targets, n blend partners and 20n controls.
    # Reserve the first group for tuning and two per run for calibration and testing.
    held = rng.choice(list(unique.values()), 7*22*n, replace=False).reshape(7, 22*n)
    excluded = {keys[i] for i in held.ravel()}
    pool = [i for i, key in enumerate(keys) if key not in excluded]
    return pool, held


def inject(ref, partners, rng, hard=False):
    box = ref.copy()
    for row in box:
        h, w = rng.integers(3, 7, 2) if hard else rng.integers(7, 15, 2)
        r, c = rng.integers([33-h, 33-w])
        row[r:r+h, c:c+w] = 255
    noise = rng.integers(0 if hard else 5, 30 if hard else 95, ref.shape)
    gaussian = np.clip(ref + rng.normal(0, 40 if hard else 200, ref.shape), 0, 255)
    blend = (ref + partners) / 2
    return dict(negative=255-ref, box=box, uniform=np.minimum(255, ref+noise).astype('f'),
                blend=blend.round() if hard else blend,
                gaussian=(gaussian.round() if hard else gaussian).astype('f'))


def thresholds(scores, truth):
    cuts = []
    for col in scores.T:
        p, r, t = precision_recall_curve(truth, col)
        f1 = 2*p*r / np.maximum(p+r, 1e-12)
        i = f1[:-1].argmax()
        cuts.append(float(t[i] if i == 0 else (t[i]+t[i-1])/2))
    return cuts


def benchmark(models, controls, changes, cuts=None):
    data = np.concatenate([controls, *changes.values()])
    values = score(models, data)
    truth = np.arange(len(data)) >= len(controls)
    if cuts is None:
        return thresholds(values, truth)
    results = {}
    for name, col, cut in zip(METHODS, values.T, cuts):
        pred = col >= cut
        tp = (truth & pred).sum()
        precision = tp / max(1, pred.sum())
        recall = tp / truth.sum()
        # Reuse the same controls for each corruption to keep AP comparable.
        by_kind = {}
        parts = np.split(col[len(controls):], len(changes))
        for kind, positive in zip(changes, parts):
            pair = np.r_[col[:len(controls)], positive]
            by_kind[kind] = float(average_precision_score(
                np.arange(len(pair)) >= len(controls), pair))
        results[name] = dict(AP=float(np.mean(list(by_kind.values()))), by_kind=by_kind,
                             AUC=float(roc_auc_score(truth, col)), precision=float(precision),
                             recall=float(recall), accuracy=float((pred == truth).mean()),
                             F1=float(2*tp / (truth.sum()+pred.sum())))
    return results


def recovery_metrics(x, base, ids, other, injected):
    ref = x[ids]
    n = len(ids)
    # The full reference bank contains each true source among competing images.
    b = x[base].reshape(len(base), -1)
    rows = {}
    for kind, values in injected.items():
        q = values.astype('f')
        metrics = {}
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
    return rows


def experiment(x, base):
    keys = [family(row) for row in x]
    runs = []
    pool, held = split(keys, np.sort(base))
    for i, seed in enumerate((26, 27, 28)):
        rng = np.random.default_rng(8200 + seed)
        train = rng.choice(pool, 24000, replace=False)
        calibration, test = held[1+2*i:3+2*i]
        models, losses, seconds = fit(x[train], seed)
        cal = inject(x[calibration[:100]], x[calibration[100:200]], rng)
        # Calibrate once and keep the same cutoffs for the harder test.
        cuts = benchmark(models, x[calibration[200:]], cal)
        ids, other = test[:100], test[100:200]
        run = dict(seed=seed, losses=losses, seconds=seconds, cuts=cuts)
        for setting in ('standard', 'hard'):
            changes = inject(x[ids], x[other], rng, hard=setting == 'hard')
            run[setting] = benchmark(models, x[test[200:]], changes, cuts)
            if seed == 26 and setting == 'standard':
                first_models = models
                archive_scores = score(models, x)
                recovery = recovery_metrics(x, base, ids, other, changes)
                examples = np.stack([a[0] for a in changes.values()])
        runs.append(run)
    return archive_scores, dict(methods=METHODS, runs=runs, recovery=recovery), first_models, examples
