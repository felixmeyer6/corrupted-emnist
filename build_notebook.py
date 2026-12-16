"""Generate a standalone notebook by inlining the package's tested functions."""
from pathlib import Path
import nbformat as nb

book = nb.v4.new_notebook(metadata={'kernelspec': dict(name='python3', language='python',
                                                       display_name='Python 3')})
def md(s):
    book.cells.append(nb.v4.new_markdown_cell(s.strip()))

def code(s):
    book.cells.append(nb.v4.new_code_cell(s.strip()))

def module(name):
    lines = Path(f'emnist/{name}.py').read_text().splitlines()
    code('\n'.join(line for line in lines[1:] if not line.startswith('from .')))


md("""# Recovering corrupted EMNIST

We were given 131,057 images of handwritten characters, each just 32 × 32 pixels. Some had been altered, but we didn't know which ones or how. We couldn't use the original EMNIST or MNIST datasets either.

One thing we noticed straight away was how often the same letter came up. That gave us a way to check our guesses. If someone had covered part of a letter with a white rectangle, could we find the same letter elsewhere in the file with the missing strokes still visible?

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
md("""## 2) Can we recover the original letters?

We started with the easiest case. For a letter on a white background, we replaced each pixel $x$ with $255-x$ and looked for an exact copy. All 241 full inversions had a match. Three more had black padding, so we inverted just the rectangle inside the padding.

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
md("""## 3) How well do two unsupervised methods spot the changes?

So far we've used clues specific to the file. We also wanted to know what a model would pick up on its own. We trained both methods on the same 24,000 unlabelled images. Some of them may be corrupted.

Our **autoencoder** compresses 1,024 pixels into 48 numbers and tries to reconstruct the image. We rank images by the average squared difference between the input and the reconstruction. A rare but perfectly valid letter can also be hard to reconstruct.

For the **Isolation Forest**, we chose a few measurements such as how bright the border is, how much of the image contains ink and how many pixels have fractional values. The forest repeatedly splits the data at random. Images that take fewer splits to separate from the rest receive higher anomaly scores.

We look at the 1,500 highest scores from each method to compare what they find. This gives both methods the same number of images to review. We use the pixel checks from Section 2 to decide which repairs to make.""")
module('models')
md("""## 4) How do we evaluate this without labels?

We took 100 apparently ordinary images and corrupted each of them in five different ways. For blends we used another 100 images as partners. We compared each group of 100 altered images with the same 2,000 unaltered controls. To avoid training on a shifted copy of a test letter, we grouped images by their pixels after trimming the black margins and kept those groups out of training.

**Detection.** ROC AUC measures how often an altered image ranks above a control. Average precision (AP) tells us how well the detector brings altered images to the top of the list. Only 100 out of 2,100 images are positives in each test, so random ranking gives an AP of roughly 0.048.

**Recovery.** Here we deliberately left the originals among more than 120,000 candidates. We counted exact recoveries and measured the root mean squared error (RMSE) in grey levels before and after repair. For a blend we scored both letters, allowing either order. This experiment asks whether we can find an existing original. It can't tell us how well we'd reconstruct a letter that was missing altogether.""")
module('evaluate')
code("""scores, metrics, losses, families = experiment(x, base)
np.savez_compressed(out/'audit.npz', labels=labels, first=first, sources=sources,
                    gap=gap, scores=scores)
print('Distinct ordinary crops', families)
print('Training MSE by epoch', np.round(losses, 5))
print(f'{"injection":12}', ' '.join(f'{k:>9}' for k in metrics['box']))
for k, row in metrics.items():
    print(f'{k:12}', ' '.join(f'{v:9.4f}' for v in row.values()))
for j, method in enumerate(['Autoencoder','Isolation Forest']):
    top = scores[:,j].argsort()[-1500:]
    print(method, '· top 1,500', Counter(labels[top].tolist()))
review = np.flatnonzero(labels != 'other')
print('Highest scores among the handwriting candidates')
gallery({name: x[review[scores[review,j].argsort()[-8:][::-1]]]
         for j, name in enumerate(['Autoencoder','Isolation Forest'])})""")
code("""fig, axes = plt.subplots(1,2, figsize=(11,3.3))
for ax, names, title in zip(axes, [('AE_AP','IF_AP'),('RMSE_in','RMSE_out')],
                            ['Detection · average precision','Recovery · pixel RMSE']):
    for j, name in enumerate(names):
        ax.barh(np.arange(5)+.36*(j-.5), [r[name] for r in metrics.values()],
                height=.34, color=['#456399','#128675'][j], label={'AE_AP':'Autoencoder', 'IF_AP':'Isolation Forest',
                                     'RMSE_in':'Before', 'RMSE_out':'After'}[name])
    ax.set_yticks(range(5), metrics.keys())
    ax.set_title(title, loc='left')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1,1.08), ncol=2)
    ax.spines[['right','top']].set_visible(False)
plt.tight_layout()
plt.show()""")
md("""## What we learned

The blends were the most interesting result. The autoencoder's average precision was 0.045, about what we'd get by chance. A blend can look strange to us and still be easy to reconstruct because averaging softens the strokes. The Isolation Forest reached 0.894. We gave it the fraction of non-integer pixels, which is a useful clue here. It would be worth repeating the experiment after rounding the blends to see how much that feature matters.

For heavy Gaussian noise we recovered 95 of the 100 simulated originals exactly. The pixel error fell from 115.1 to 6.4 grey levels. All 100 trials for each of the other four transformations gave an exact match.

We wouldn't apply those percentages directly to the original file. We chose the simulated corruptions after examining it, and we knew the sources were available. A harder follow-up would be to remove each source and its shifted copies, then see how well a denoising autoencoder could fill in the missing strokes.""")
nb.write(book, 'ThevarajaBaumelouMeyer.ipynb')
