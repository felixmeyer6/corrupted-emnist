"""Three detectors fitted on the same unlabelled rows."""
from time import perf_counter
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter1d, uniform_filter1d
from sklearn.ensemble import IsolationForest
import torch
from torch import nn

METHODS = ('Dense AE', 'Conv AE', 'Isolation Forest')


def features(x):
    """Four indicators measured before rescaling or rounding the input."""
    white = minimum_filter(x == 255, (1, 3, 3), mode='constant')[:, 1:-1, 1:-1]
    # Require a drop of more than 96 along a complete side of a white square.
    horizontal = maximum_filter1d(x, 3, axis=2)[:, :, 1:-1] < 159
    vertical = maximum_filter1d(x, 3, axis=1)[:, 1:-1, :] < 159
    edge = np.zeros_like(white)
    edge[:, 1:] |= horizontal[:, :-3]
    edge[:, :-1] |= horizontal[:, 3:]
    edge[:, :, 1:] |= vertical[:, :, :-3]
    edge[:, :, :-1] |= vertical[:, :, 3:]
    return np.column_stack([(x != np.floor(x)).any((1, 2)),
                            (x > 0).mean((1, 2)) > .5,
                            (white & edge).any((1, 2)),
                            (x == 255).mean((1, 2)) > .25]).astype('f')


def dense_ae():
    return nn.Sequential(
        nn.Flatten(), nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 160), nn.ReLU(),
        nn.Linear(160, 256), nn.ReLU(), nn.Linear(256, 1024), nn.Unflatten(1, (1, 32, 32)))


def conv_ae():
    return nn.Sequential(
        nn.Conv2d(1, 16, 4, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 96),
        nn.Linear(96, 1024), nn.ReLU(), nn.Unflatten(1, (64, 4, 4)),
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(16, 1, 4, 2, 1))


def fit(images, seed):
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else (
        'mps' if torch.backends.mps.is_available() else 'cpu')
    networks, curves, times = [], {}, {}
    for name, make, epochs in zip(METHODS, (dense_ae, conv_ae), (16, 8)):
        start = perf_counter()
        torch.manual_seed(seed)
        target = device if make is conv_ae else 'cpu'
        net = make().to(target)
        data = torch.from_numpy(images[:, None] / 255).float().to(target)
        opt = torch.optim.Adam(net.parameters(), lr=.002)
        curves[name] = []
        for epoch in range(epochs):
            total = torch.zeros((), device=target)
            for idx in torch.randperm(len(data)).split(256):
                batch = data[idx.to(target)]
                # Only the dense model sees a noisy input. Keep the target intact.
                inputs = batch
                if make is dense_ae:
                    inputs = (batch + .04 * torch.randn_like(batch)).clamp(0, 1)
                losses = nn.functional.binary_cross_entropy_with_logits(
                    net(inputs), batch, reduction='none').mean((1, 2, 3))
                # After warm-up, limit the influence of possible anomalies.
                if epoch >= 2:
                    losses = losses.topk(max(1, int(.96 * len(batch))), largest=False).values
                loss = losses.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            curves[name].append(total.item() / len(data))
        net.eval()
        ref = errors(net, images[:4000])
        center = np.median(ref, axis=0)
        scale = 1.4826 * np.median(abs(ref - center), axis=0)
        networks.append((net, center, np.maximum(scale, 1e-6)))
        times[name] = perf_counter() - start
    start = perf_counter()
    forest = IsolationForest(n_estimators=120, max_samples=1024, random_state=seed)
    forest.fit(features(images))
    times[METHODS[2]] = perf_counter() - start
    return (networks, forest), curves, times


@torch.inference_mode()
def reconstruct(net, images):
    t = torch.from_numpy(images[:, None] / 255).float().to(next(net.parameters()).device)
    return net(t).sigmoid()[:, 0].cpu().numpy() * 255


def errors(net, images):
    """Measure overall reconstruction loss and the sharpest missed edge."""
    x = images / 255
    y = reconstruct(net, images) / 255
    ce = -(x * np.log(y + 1e-7) + (1-x) * np.log(1-y + 1e-7))
    residual = x - y
    edge = np.zeros(len(x))
    for axis in (1, 2):
        # Average along the edge so a single unusual pixel counts less.
        jump = np.diff(residual, axis=axis)
        line = uniform_filter1d(jump, 3, axis=3-axis, mode='constant')
        edge = np.maximum(edge, abs(line).max((1, 2)))
    return np.column_stack([ce.mean((1, 2)), edge])


def score(models, images):
    networks, forest = models
    rows = []
    for i in range(0, len(images), 512):
        batch = images[i:i+512]
        # Either a large overall loss or a sharp local error can flag an image.
        scores = [((errors(net, batch) - center) / scale).max(1)
                  for net, center, scale in networks]
        rows.append(np.column_stack([*scores, features(batch)]))
    values = np.vstack(rows)
    # Flip the forest score so larger values mean more anomalous for all three.
    return np.column_stack([values[:, :2], -forest.score_samples(values[:, 2:])])
