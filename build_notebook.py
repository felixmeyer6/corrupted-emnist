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

We were given 131,057 images of handwritten characters, each just 32 × 32 pixels. Some had been altered, but we didn't know which ones or how. We couldn't use the original EMNIST or MNIST datasets either.

Can a model spot a damaged letter just by looking at the pixels? We compared two autoencoders with an Isolation Forest. We also used repeated images to recover missing strokes.

We used OpenAI Codex through T3 Code for this group project. Under human supervision, the agent wrote parts of the code, suggested methods, ran experiments and helped us draft the analysis.

To run the notebook, place `all_imagesfinal.npz` next to it or in Downloads. We used Python 3.13 with NumPy, SciPy, scikit-learn, Matplotlib and PyTorch. All image indices start at zero.""")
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
md("""## 1) What is unusual?

The first 2,000 images and the last 1,000 all appear somewhere in the middle of the file. We chose those boundaries after looking at how often images repeat at different positions. We only count two images as exact copies if every pixel agrees. Moving the same letter one pixel to the left is enough for us to keep both versions.

The pixel values gave us another clue. Most images have a dark background and integer grey levels. Some have values like 127.5. If we average a white pixel (255) and a black one (0), that's exactly what we get. This suggested that some images might be averages of two others. We can test that idea across every pixel.

We also saw white backgrounds, unusually bright backgrounds and a group with much more irregular decimal values. We use these patterns to form initial groups. We set aside 257 other outliers with either purely binary pixels or dense, dim interiors. All these rules depend on how this particular file stores its images.""")
code("""initial = signatures(x)
print(Counter(initial.tolist()))
gallery({k: x[np.flatnonzero(initial == k)[:8]] for k in
         ['ordinary','negative','uniform','gaussian','blend']})
noisy_border = x[initial == 'gaussian', 0].ravel()
print('Continuous group, top row fractions at 0 and 255',
      (noisy_border == 0).mean(), (noisy_border == 255).mean())""")
md("""## 2) What happened to these images?

We checked our guesses against other rows. These checks guide recovery. The three detectors learn without these group labels.

**Inversion.** Replacing $x$ with $255-x$ gave an exact match for all 241 full inversions. For three padded images we only inverted the interior.

**White rectangles.** A thick pen stroke can also produce a solid white square. We therefore looked for a second image that agreed everywhere outside the white area and checked that a single rectangle could explain all the differences. We also flagged unmatched cases with at least 20 abrupt changes of 250 grey levels or more along the edges of white regions.

**Brighter backgrounds.** In 244 images, even the darkest pixel had value 5. We tried subtracting 49.5, the midpoint of the range 5 to 94, to find a likely match. We then checked whether adding a value in that range to each source pixel could produce the observation, allowing the result to saturate at 255. This tells us a match is possible. It doesn't establish that the noise was uniformly distributed.

**Two letters in one image.** For a suspected blend $Q$, we need two images $A$ and $B$ such that $A+B=2Q$. Checking every possible pair would be expensive. Instead we compute a weighted sum of the pixels in each image. Given one candidate, we can look up the sum its partner would need. We then verify the equality on all 1,024 pixels.

**Heavy noise.** On the top row, where we expect mostly black pixels, about half the values are zero and 10% are white. This is roughly what we'd expect if we added Gaussian noise with a standard deviation of 200 and clipped the result to [0, 255]. A recorded zero could have come from any value below zero. We account for that whole probability when ranking matches, and do the same at 255. If the two best candidates score almost equally well, we have little reason to prefer one over the other.""")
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
md("""## 3) Three ways to spot an anomaly

**Dense autoencoder.** We flatten each image into 1,024 values. The network compresses them into 48 numbers and tries to reconstruct the input. We train it with mean squared error (MSE). A rare style of handwriting can also be hard to reconstruct.

**Convolutional autoencoder.** Here we keep the spatial layout. Filters can pick up curves and strokes wherever they occur. We use the same 48-number bottleneck. One early MSE run stalled, so we switched to binary cross-entropy and a lower learning rate. Both models rank images by reconstruction MSE. The comparison includes both the architecture and the training choices.

**Isolation Forest.** Each tree splits the data at random. Images that take fewer splits to isolate get higher scores. We give it four yes-or-no questions.

- Does any pixel have a fractional value?
- Are more than half the pixels nonzero?
- Does a solid white 3 × 3 patch have a brightness drop above 96 along a whole side?
- Are more than a quarter of the pixels pure white?

We chose these features after looking at the archive and testing simulated changes. For example, a thick pen stroke fooled our first white-square check. Looking at the edge helped us distinguish it from a pasted rectangle.""")
module('models', end='def fit(')
md("""We fit all three models to the same 24,000 unlabelled rows per run. Each autoencoder trains for eight epochs. The forest uses 120 trees with 1,024 samples per tree.""")
module('models', start='def fit(')
md("""## 4) A fair comparison without clean data

We need known answers to score the detectors. We took apparently ordinary images from this file and changed them ourselves. We grouped exact translations by trimming black margins. Each group stays in one split per run.

Each test uses 100 targets, 100 blend partners and 2,000 controls. We apply each change to the same targets. We repeat the experiment with seeds 26, 27 and 28.

| Change | Standard test | Harder test |
|---|---|---|
| Inversion | Reverse brightness | Same, as a check |
| White rectangle | Sides of 7–14 pixels | Sides of 3–6 pixels |
| Added brightness | Add 5–94 and clip | Add 0–29 and clip |
| Blend | Average two images | Round the average |
| Gaussian noise | Standard deviation 200 | Standard deviation 40, then round |

The models fit without labels. We use a separate set of simulated examples to choose each score cutoff by F1. We then freeze the cutoffs. The controls passed our earlier pixel checks, so the benchmark may favour the forest.""")
module('evaluate', end='def recovery_metrics(')
md("""We also test recovery on the first standard split. We keep the original images in the search pool. For blends we score both letters in whichever order gives the lower error.""")
module('evaluate', start='def recovery_metrics(')
code("""scores, report, models, examples = experiment(x, base)
runs = report['runs']
np.savez_compressed(out/'audit.npz', labels=labels, first=first, sources=sources,
                    gap=gap, scores=scores, methods=METHODS)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
for ax, name, loss in zip(axes, METHODS, ['MSE', 'Cross-entropy']):
    for run in runs:
        ax.plot(range(1, 9), run['losses'][name], label=run['seed'])
    ax.set(title=name, xlabel='Epoch', ylabel=loss)
    ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
print('Inversion, rectangle, positive noise, blend and Gaussian noise')
gallery({'Input': examples, **{name: reconstruct(net, examples)
        for name, net in zip(METHODS, models[0])}}, 5)""")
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
print('Fit time is shared across tests. Conv AE device:', next(models[0][1].parameters()).device)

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
md("""### Why did Isolation Forest win?

We expected spatial information to help. It did. The convolutional autoencoder improved on the dense model, especially when we brightened the background. But the forest ranked all five standard changes perfectly.

The changes left simple clues. A single half-integer pixel can give away a blend. A white rectangle often has a much sharper edge than a pen stroke. We chose the four features to capture clues like these. In our earlier checks, flagging an image whenever any feature was present worked just as well on the standard simulations. Much of the advantage comes from the features.

### What changes when the task gets harder?

Rounding a blend barely changes its appearance. Yet the forest's AP fell from 1.000 to about 0.054. The convolutional model reached about 0.14 on rounded blends. It did better here, although both struggled.

The forest still led on mean AP and F1. The convolutional model had a slightly higher pooled ROC AUC on the harder test. These metrics answer different questions. A model can rank many anomalies above ordinary letters and still make mistakes at the top of the list.

A misplaced stroke could leave all four features unchanged. A model that learns spatial structure might then have an advantage. We would need another test to find out.""")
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

The forest was our best detector on average precision for these simulations. Its strength was how closely the four features matched the changes we found. Rounding the blends exposed the cost of relying on those clues.

Repeated letters made recovery possible. We recovered 95 of 100 heavily noisy images exactly when we knew the sources were available. On the supplied file we have no such guarantee. We would next test how well a denoising model can restore a letter after removing all copies of its source.""")
nb.write(book, 'ThevarajaBaumelouMeyer.ipynb')
