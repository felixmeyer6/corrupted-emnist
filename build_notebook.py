"""Generate a standalone notebook by inlining the package's tested functions."""
from pathlib import Path
import nbformat as nb

book = nb.v4.new_notebook(metadata={'kernelspec': dict(name='python3', language='python',
                                                       display_name='Python 3')})
def md(s):
    book.cells.append(nb.v4.new_markdown_cell(s.strip()))

def code(s):
    book.cells.append(nb.v4.new_code_cell(s.strip()))

def module(name, start=None, end=None):
    lines = Path(f'emnist/{name}.py').read_text().splitlines()
    source = '\n'.join(line for line in lines[1:] if not line.startswith('from .'))
    if start:
        source = source[source.index(start):]
    if end:
        source = source[:source.index(end)]
    code(source)


md("""# Recovering corrupted EMNIST

We were given a dataset of 131,057 images of handwritten characters (32 × 32 pixels), some of which had been corrupted. We had no prior knowledge of which images were corrupted or how, and couldn't use the original EMNIST or MNIST datasets.

The objective is twofold: identify corrupted images by comparing two autoencoder architectures and an Isolation Forest, and try to recover the original images by leveraging redundancies in the dataset.

For this group project, we used OpenAI Codex through T3 Code. Under our supervision, the agent contributed to the implementation, suggested methodological approaches, ran experiments and helped write the analysis.

To run the notebook, place `all_imagesfinal.npz` in the same directory as the notebook or in Downloads. We used Python 3.13 with NumPy, SciPy, scikit-learn, Matplotlib and PyTorch. All indices are zero-based.""")
module('detect')
code("""from collections import Counter
import matplotlib.pyplot as plt

path = Path('all_imagesfinal.npz')
if not path.exists():
    path = Path.home()/'Downloads'/path
x = load(path)
print(x.shape, x.dtype, x.min(), x.max())

def gallery(rows, width=8):
    fig, axes = plt.subplots(len(rows), width, figsize=(11, 1.32*len(rows)), squeeze=False)
    for axrow, (label, images) in zip(axes, rows.items()):
        for ax, image in zip(axrow, images):
            ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set(xticks=[], yticks=[])
        axrow[0].set_ylabel(label, rotation=0, ha='right', va='center')
    plt.tight_layout(pad=.4)
    plt.show()

gallery({'Start': x[:8], 'Middle': x[len(x)//2:len(x)//2+8], 'End': x[-8:]})
print('Repeated rows at both ends, relative to the interior')
interior = set(map(bytes, x[2000:-1000]))
for part in (x[:2000], x[-1000:]):
    print(sum(bytes(row) in interior for row in part), 'of', len(part))
del interior""")
md("""## 1) Exploring the dataset

Interestingly, the first 2,000 and last 1,000 images all have an exact duplicate somewhere in the middle of the dataset. We identified these boundaries by looking at the proportion of duplicates depending on their position in the file. By exact duplicates, we mean that all pixels are identical (a translation of one pixel is enough for two images to be considered distinct).

Another interesting observation is that while most images have a black background and integer pixel values, some contain fractional values such as 127.5. This could for instance result from averaging two images: (255 + 0)/2 = 127.5. We can verify this hypothesis pixel by pixel.

We also observe images with white backgrounds, brighter backgrounds and more irregular fractional values. Based on these observations, we define a first set of groups. We isolate an additional 257 outliers with either exclusively binary pixel values or dense, dim interiors. These heuristics are specific to the dataset we were given.""")
code("""initial = signatures(x)
print(Counter(initial.tolist()))
gallery({k: x[np.flatnonzero(initial == k)[:8]] for k in
         ['ordinary','negative','uniform','gaussian','blend']})
noisy_border = x[initial == 'gaussian', 0].ravel()
print('Continuous group, top row fractions at 0 and 255',
      (noisy_border == 0).mean(), (noisy_border == 255).mean())""")
md("""## 2) Identifying the corruption mechanisms

We try to validate our hypotheses by finding the original images elsewhere in the dataset. Note that these groups are used for recovery, not as labels to train our anomaly detection models.

**Inversion.** Applying the transformation $255-x$ yields an exact match for all 241 fully inverted images. For three padded images, we only invert the interior.

**White rectangles.** The difficulty here is that a thick handwriting stroke can also contain a solid white square. We therefore look for an image that is identical outside the white region and verify that all differences can be explained by a single rectangle. For unmatched images, we also flag cases with at least 20 pixel intensity drops of 250 or more along the edges of white regions.

**Brighter backgrounds.** We identified 244 images whose minimum pixel value is 5. To find a potential original image, we subtract 49.5 (the midpoint between 5 and 94). We then verify whether adding a value between 5 and 94 to each original pixel could explain the corrupted image, accounting for clipping at 255. This validates the compatibility of the match, but not the uniformity of the noise distribution.

**Blended images.** Given a corrupted image $Q$, we want to find two images $A$ and $B$ such that $A+B=2Q$. Rather than testing every possible pair, we compute a weighted sum of the pixels of each image. For a given candidate, we can directly look up the weighted sum of its potential counterpart and then verify the equality across all 1,024 pixels.

**Gaussian noise.** Looking at the top row (where we would typically expect black pixels), roughly 50% of pixels are black and 10% are white. This is consistent with Gaussian noise with a standard deviation of 200, clipped to [0, 255]. When computing the likelihood of a candidate, we account for the fact that a pixel value of 0 could result from any negative value (and similarly for 255). The likelihood gap between the two best candidates gives us an indication of how ambiguous the recovery is.""")
module('recover')
code("""labels, first, base, sources, gap = recover(x)
clean, origin = rebuild(x, labels, base, sources)
print(f'{"group":18} {"rows":>7} {"with source":>13}')
for kind in np.unique(labels):
    ix = labels == kind
    print(f'{kind:18} {ix.sum():7} {(sources[ix,0]>=0).sum():13}')
print('Exact ordinary repeats', (first != np.arange(len(x))).sum())
print('Likelihood gap, 5th / 50th / 95th percentiles', np.nanpercentile(gap,[5,50,95]).round(2))
print('Rebuilt', clean.shape)
out = Path('results')
out.mkdir(exist_ok=True)
np.savez_compressed(out/'rebuilt.npz', all_imagesfinal=clean, origin=origin)""")
md("""## 3) Anomaly detection models

We tuned both autoencoders on a separate set of simulated corruptions. We chose the settings with the highest mean average precision across the standard and harder simulations. We report only the tuned models.

**Dense autoencoder.** We flatten each image into 1,024 pixels and compress it to 160 values. During training, we add a little Gaussian noise (standard deviation 0.04 on a scale from 0 to 1) and ask the model to reconstruct the image before we added noise. We train for 16 epochs.

**Convolutional autoencoder.** The filters learn local patterns such as strokes and curves. We compress the image to 96 values and train for eight epochs without adding noise.

**How we score an image.** A small white rectangle can disappear in the average reconstruction error. We therefore look at both the mean binary cross-entropy and the sharpest edge in the difference between the input and reconstruction. We average along three neighbouring pixels to reduce the effect of isolated errors.

We put both measures on a common scale using the median and median absolute deviation of 4,000 training images. We keep the larger score. This edge measure is handcrafted, so the results reflect both the model and our scoring choices.

**Isolation Forest.** The idea behind Isolation Forest is that anomalous observations should require fewer random splits to be isolated. We use four binary features:

- Presence of fractional pixel values.
- More than 50% of nonzero pixels.
- Presence of a fully white 3 × 3 patch with an intensity drop greater than 96 along an entire side.
- More than 25% of white pixels.

We engineered these features based on our exploration of the dataset and experiments with simulated corruptions. For instance, our initial white rectangle detection feature was also capturing thick handwriting strokes, hence the additional constraint on the edges.""")
module('models', end='def fit(')
md("""For each run, we train all three models on the same 24,000 unlabelled images. Isolation Forest uses 120 trees with 1,024 samples per tree.

We train both autoencoders with binary cross-entropy and Adam (learning rate 0.002, batch size 256). After two epochs, we drop the 4% of images with the highest loss in each batch. This limits the influence of corrupted images, although we may also discard unusual handwriting.""")
module('models', start='def fit(')
md("""## 4) Evaluation protocol

Since we don't have access to the original dataset, how can we evaluate our anomaly detectors? We simulate corruptions on images that appear to be clean. To avoid leakage between splits, we group images that are identical up to translation by removing their black margins, and keep each group within the same split.

We reserve one set for tuning and two more per seed for calibration and testing. Each test set contains 100 target images, 100 blending partners and 2,000 control images. We apply each type of corruption to the same targets and repeat the experiment across three seeds (26, 27 and 28).

| Corruption | Standard test | Harder test |
| --- | --- | --- |
| Inversion | Reverse brightness | Identical (sanity check) |
| White rectangle | Sides of 7–14 pixels | Sides of 3–6 pixels |
| Added brightness | Add 5–94 and clip | Add 0–29 and clip |
| Blend | Average two images | Round the average |
| Gaussian noise | Standard deviation 200 | Standard deviation 40, then round |

While the models are trained in an unsupervised fashion, we use a separate set of simulated corruptions to select the anomaly score thresholds that maximize F1. These thresholds are then fixed for evaluation.

One limitation of this approach is that we selected our control images using the heuristics defined earlier, which could bias the evaluation in favour of the Isolation Forest.""")
module('evaluate', end='def recovery_metrics(')
md("""We also evaluate our recovery methods on the first standard split, keeping the original images in the search pool. For blended images, we compute the error for both possible orderings of the recovered images and retain the lowest one.""")
module('evaluate', start='def recovery_metrics(')
code("""scores, report, models, examples = experiment(x, base)
runs = report['runs']
np.savez_compressed(out/'audit.npz', labels=labels, first=first, sources=sources,
                    gap=gap, scores=scores, methods=METHODS)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
for ax, name in zip(axes, METHODS):
    for run in runs:
        losses = run['losses'][name]
        ax.plot(range(1, len(losses)+1), losses, label=run['seed'])
    ax.set(title=name, xlabel='Epoch', ylabel='Binary cross-entropy')
    ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
print('Inversion, rectangle, positive noise, blend and Gaussian noise')
gallery({'Input': examples, **{name: reconstruct(net, examples)
        for name, (net, _, _) in zip(METHODS, models[0])}}, 5)""")
md("""## 5) Results

Average precision (AP) measures how well the detector brings anomalies to the top of the list. We compute it separately for each change against 2,000 controls. Random ranking gives about 0.048. We average the five AP scores equally.

For the other metrics we pool the 500 changed images and 2,000 controls. ROC AUC measures ranking. Precision tells us how many flags were right. Recall tells us how many anomalies we found. F1 balances the two. Accuracy alone can mislead us here. Calling every image ordinary would give 80% accuracy.""")
code("""settings = ['standard', 'hard']
metrics = ['AP', 'AUC', 'precision', 'recall', 'F1', 'accuracy']
for setting in settings:
    print(setting.upper(), '· mean over three runs')
    print(f'{"Model":18}', *(f'{m:>9}' for m in metrics), '  Fit (s)')
    for name in METHODS:
        values = [np.mean([r[setting][name][m] for r in runs]) for m in metrics]
        seconds = np.mean([r['seconds'][name] for r in runs])
        print(f'{name:18}', *(f'{v:9.3f}' for v in values), f'{seconds:8.2f}')
print('Fit time is shared across tests. Conv AE device:', next(models[0][1][0].parameters()).device)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout='constrained')
for ax, setting, title in zip(axes, settings, ['Standard test', 'Harder test']):
    grid = np.mean([[list(r[setting][m]['by_kind'].values()) for m in METHODS]
                    for r in runs], axis=0)
    ax.imshow(grid, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(5), ['Invert', 'Box', 'Brighten', 'Blend', 'Noise'], fontsize=9)
    ax.set_yticks(range(3), METHODS)
    ax.set_title(title + ' · mean AP')
    for (i, j), val in np.ndenumerate(grid):
        ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                color='white' if val > .6 else '#18283d')
plt.show()""")
md("""### Why did Isolation Forest win the standard test?

The forest ranked all five standard changes perfectly. The changes left simple clues. A single half-integer pixel can give away a blend. A white rectangle often has a much sharper edge than a pen stroke. We chose the four features to capture clues like these. In our earlier checks, flagging an image whenever any feature was present worked just as well on the standard simulations. Much of the advantage comes from the features.

### What changes when the task gets harder?

Rounding a blend barely changes its appearance, but it removes the fractional pixels that gave it away. Both autoencoders ranked rounded blends much better than the forest. The extra grey pixels in a blend may be enough to explain this advantage. We cannot conclude that the models recognised two overlapping letters. The forest still had a clear advantage on small white rectangles.

On the harder test, both autoencoders led on mean AP. The forest had the highest F1 at the thresholds we chose on standard simulations. AP measures ranking across thresholds, while F1 depends on where we set the cutoff.""")
md("""### Where do the models disagree on the supplied file?

We use the first run's thresholds. For each model we show five handwriting candidates it flagged that at least one other model missed. We cannot tell which model was right from these scores alone.""")
code("""flags = scores >= runs[0]['cuts']
print('Images flagged', dict(zip(METHODS, flags.sum(0).tolist())))
disagreement = ~flags.all(1) & (labels != 'other')
choices = {}
for j, method in enumerate(METHODS):
    idx = np.flatnonzero(disagreement & flags[:, j])
    choices[method] = x[idx[np.argsort(-scores[idx, j])[:5]]]
gallery(choices, 5)""")
md("""## 6) How much could we recover?

We used the source matches from Section 2 for the rebuild. The detector scores tell us which rows to inspect. They cannot tell us what was under a white rectangle.

The table shows 100 simulated trials per change. RMSE measures pixel error on a scale from 0 to 255. Lower is better.""")
code("""print(f'{"Change":12} {"Exact":>8} {"RMSE before":>14} {"RMSE after":>12}')
for kind, row in report['recovery'].items():
    print(f"{kind:12} {row['exact']:8.0%} {row['RMSE_in']:14.2f} {row['RMSE_out']:12.2f}")""")
code("""rows = {}
for k in ['negative','box','uniform','gaussian','blend']:
    ix = np.flatnonzero((labels == k) & (sources[:, 0] >= 0))[:8]
    rows[k] = x[ix]
    rows['source A' if k == 'blend' else k+' · estimate'] = x[sources[ix, 0]]
rows['source B'] = x[sources[ix, 1]]
gallery(rows)
unresolved = np.flatnonzero(np.isin(labels,['box','blend','padded_noise']) & (sources[:,0]<0))
print('Unresolved rows', unresolved)
gallery({'Unresolved 1–6': x[unresolved[:6]], 'Unresolved 7–12': x[unresolved[6:]]}, 6)""")
md("""We could explain 245 of the 248 suspected blends exactly. We also found 246 matches for the 249 white rectangles. For those letters we can check the visible strokes, but we can't tell for sure what was under the rectangle. The 265 heavily noisy images are harder still. The search always returns a best match, even if the original is missing.

The last two rows above show the 12 cases we left unresolved. These were three blends, three white rectangles and six noisy images with padding.

Why does the rebuilt file have **121,599 images**? We started with 129,544 images that passed our checks, removed 7,948 exact repeats and added the three letters we inverted inside their padding. When we recovered a letter by finding it elsewhere in the file, we already had that copy. Adding it again would give it extra weight.""")
md("""## Conclusion

Isolation Forest won on the standard test. Both tuned autoencoders ranked anomalies better on average on the harder test. We designed the four features around the changes we found. Rounding the blends exposed the cost of relying on those clues.

Repeated letters made recovery possible. We recovered 92 of 100 heavily noisy images exactly when we knew the sources were available. On the supplied file we have no such guarantee. We would next test how well a denoising model can restore a letter after removing all copies of its source.

We believe a few carefully chosen features can be enough to reverse-engineer the simple manipulations used in this exercise. In real-world images, it is much harder to anticipate every type of anomaly. For instance, a misplaced stroke could leave all four of our features unchanged. A convolutional autoencoder may be better suited to detecting such anomalies because it can learn how strokes usually fit together.""")
nb.write(book, 'ThevarajaBaumelouMeyer.ipynb')
