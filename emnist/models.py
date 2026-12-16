"""Two independent unsupervised scores fitted to the same unlabelled sample."""
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import IsolationForest


def features(x):
    rim = np.concatenate([x[:, 0], x[:, -1], x[:, 1:-1, 0], x[:, 1:-1, -1]], 1)
    edges = np.abs(np.diff(x, axis=1))
    return np.column_stack([x.mean((1, 2)), x.std((1, 2)), rim.mean(1), rim.std(1),
                            (x == 255).mean((1, 2)), (x > 0).mean((1, 2)),
                            (x % 1 != 0).mean((1, 2)), edges.mean((1, 2)),
                            edges.max((1, 2)), (edges > 245).mean((1, 2))])


def fit(x, train, seed=26):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    forest = IsolationForest(n_estimators=120, max_samples=1024, random_state=seed)
    forest.fit(features(x[train]))
    net = nn.Sequential(nn.Flatten(), nn.Linear(1024, 256), nn.ReLU(),
                        nn.Linear(256, 48), nn.ReLU(), nn.Linear(48, 256),
                        nn.ReLU(), nn.Linear(256, 1024), nn.Sigmoid())
    optimizer = torch.optim.Adam(net.parameters(), lr=.002)
    data = torch.from_numpy(x[train]).float() / 255
    losses = []
    for _ in range(8):
        total = 0.
        for ix in torch.randperm(len(data)).split(256):
            batch = data[ix]
            loss = (net(batch) - batch.flatten(1)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ix)
        losses.append(total / len(data))
    return net.eval(), forest, losses


@torch.inference_mode()
def score(models, x):
    net, forest, _ = models
    errors, stats = [], []
    for i in range(0, len(x), 2048):
        batch = x[i:i+2048]
        t = torch.from_numpy(batch).float() / 255
        errors.append((net(t) - t.flatten(1)).square().mean(1).numpy())
        stats.append(features(batch))
    return np.column_stack([np.concatenate(errors), -forest.score_samples(np.vstack(stats))])
