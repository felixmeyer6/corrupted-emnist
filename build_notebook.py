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
**Unsupervised Deep Learning · Validation 2026 · Part 2**

Can repeated handwriting help distinguish a damaged image from a rare but valid letter? We first look for unusual pixel patterns, compare two learned anomaly scores and test whether other rows explain the suspect pixels. The final section reconstructs the hidden image.

**AI assistance.** I used OpenAI Codex as a coding agent for our group project. Under human supervision, the agent wrote parts of the code, proposed detection and recovery methods, ran experiments and helped draft the analysis and notebook. The decoder source is credited in the bonus section.

**Reproduction.** Use Python 3.11–3.13 with NumPy 2+, SciPy 1.13+, scikit-learn 1.5+, Matplotlib 3.9+, PyTorch 2.6+, Pillow and zxing-cpp 2.3+. Place `all_imagesfinal.npz` beside this notebook or in Downloads. The code is included here so no repository files are required. Only the bonus needs a network connection on first run for the 167 MiB decoder. The main analysis uses no external images, labels or clean datasets. All row numbers start at zero.""")
module('detect')
code("""import os
from collections import Counter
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

gallery({'Start': x[:8], 'Every 1,000': x[48000:56000:1000], 'End': x[-8:]})
print('Repeated rows at both ends, relative to the interior')
interior = set(map(bytes, x[2000:-1000]))
for part in (x[:2000], x[-1000:]):
    print(sum(bytes(row) in interior for row in part), 'of', len(part))
del interior""")
md("""## 1 · What is unusual?

The first rows repeat the same shapes at different offsets. The end blocks were selected after inspecting duplicate frequencies by index. We count byte-identical ordinary rows once, while retaining translations. Repetition could reflect augmentation or sampling with replacement. Its cause cannot be established from pixels alone.

Ordinary strokes mostly have a black frame and integer intensities. A white frame suggests inversion. A strictly positive floor of 5 suggests additive noise. Fractional pixels separate half-integer averages from continuous noise. We also flag unusually dense 28 × 28 regions with black padding, binary images and repeated four-pixel header blocks above four patches with peaks in [150, 230). These exploratory rules depend on this file's encoding. A square of saturated pixels alone also occurs in thick handwriting, so we require a compatible second observation or at least 20 adjacent jumps of 250 levels or more.""")
code("""initial = signatures(x)
print(Counter(initial.tolist()))
gallery({k: x[np.flatnonzero(initial == k)[:8]] for k in
         ['ordinary','negative','uniform','gaussian','blend','tile']})
noisy_border = x[initial == 'gaussian', 0].ravel()
print('Continuous group, top row fractions at 0 and 255',
      (noisy_border == 0).mean(), (noisy_border == 255).mean())""")
md("""## 2 · Recovery by matching observations

* **Negatives** invert exactly with $255-x$. In padded negatives only the occupied bounding box is inverted.
* **White boxes** hide pixels. Search for the image with least squared error outside saturation, then require exact agreement outside a solid rectangle. A match does not prove that the hidden strokes are unique.
* **Positive noise** is consistent with adding integers from 5 through 94 and clipping. Search near the midpoint correction, then verify every pixel against this interval, allowing saturation. A feasible match can still be ambiguous.
* **Blends** satisfy $2Q=A+B$. A linear projection preserves sums. Sort projected keys once and look up complements for each candidate, then verify all 1,024 pixels. Both components are retained by reference.
* **Strong noise** has roughly half the background at zero and a tenth at 255. This fits a zero-mean Gaussian with standard deviation around 200 clipped to the intensity range. Rank each candidate by the sum of Gaussian log densities for interior pixels and log tail probabilities at the two limits. The gap between the best two scores measures separation, not calibrated confidence.

The reference bank contains unique ordinary candidates from this file. This is a retrieval problem. If the source is missing, a plausible nearest neighbour can be wrong. The rebuilt archive keeps each distinct ordinary candidate once and adds inversions without an existing counterpart. It excludes payloads and uncertain extra observations. The audit preserves source indices so the operation can be reviewed.""")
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
gallery({'Set aside': x[unresolved[:6]], 'Set aside ': x[unresolved[6:]]}, 6)""")
md("""We found 241 full inversions, 246 boxes with compatible sources, 244 feasible positive-noise matches and 245 exact blend decompositions. Three padded negatives were inverted locally. Three boxes, three blends and six padded noisy images have no accepted recovery. The 265 strongest noise matches are estimates. Keeping the original bank avoids counting those estimates as additional independent letters. The original size and class proportions cannot be recovered with certainty.""")
md("""## 3 · Two unsupervised detectors

The first detector is a fully connected autoencoder with a 48-dimensional bottleneck. A high reconstruction MSE suggests a shape the network did not learn. The second is an Isolation Forest using ink coverage, brightness, border, fractional-value and edge statistics. Its trees isolate unusual feature combinations with few splits. Both train on the same 24,000 unlabelled observations, including possible anomalies. The physical rules above provide a separate, interpretable decision for recovery. We compare scores at a fixed review budget instead of assuming a known contamination rate.""")
module('models')
md("""## 4 · Evaluation without ground truth

Hold out handwriting families by hashing the nonzero bounding box. Draw 100 sources and 100 mixture partners, plus 2,000 other ordinary controls. For each of five mechanisms, compare 100 simulated positives to the controls. ROC AUC assesses ranking and average precision (AP) emphasizes the top of the list. Random AP is about 0.048. The same 100 sources are reused across mechanisms.

For recovery the unmodified sources stay in the bank of over 120,000 candidates. Measure exact matches and pixel RMSE on the 0–255 scale. Blend error uses the better of the two assignments between recovered and true pairs. Because the mechanisms were inferred from this file and controls may contain missed anomalies, these are conditional experiments. They do not measure real-world precision or recall.""")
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
gallery({name: x[scores[:,j].argsort()[-8:][::-1]]
         for j, name in enumerate(['Autoencoder','Isolation Forest'])})""")
code("""fig, axes = plt.subplots(1,2, figsize=(11,3.3))
for ax, names, title in zip(axes, [('AE_AP','IF_AP'),('RMSE_in','RMSE_out')],
                            ['Detection · average precision','Recovery · pixel RMSE']):
    for j, name in enumerate(names):
        ax.barh(np.arange(5)+.36*(j-.5), [r[name] for r in metrics.values()],
                height=.34, color=['#456399','#128675'][j], label=name)
    ax.set_yticks(range(5), metrics.keys())
    ax.set_title(title, loc='left')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1,1.08), ncol=2)
    ax.spines[['right','top']].set_visible(False)
plt.tight_layout()
plt.show()""")
md("""The autoencoder ranks Gaussian noise well but misses most blends. Averaging reduces contrast, so a smooth reconstruction can have small error even when it represents two characters. Fractional intensities make these blends easy for the forest. Rounding them would remove that clue. On simulated clipped Gaussian noise the likelihood search recovers 95 of 100 originals exactly. It reduces RMSE from about 115 to 6.4. The other four simulated mechanisms yield exact matches in this run.

The review lists are diagnostic, not labels. Unusual thick letters can score highly and a detector can learn frequent corruptions. A further test would remove all translated copies of each source from the retrieval bank and compare a denoising convolutional autoencoder against inpainting. That would address missing sources, where exact recovery is generally impossible.""")
md("""## 5 · The hidden picture

One binary image is a QR code. Its 29 × 29 modules need a white margin to scan. The remaining tiles have eight header bits and a two-by-two arrangement of digits. Reading the bits most significant first gives every address from 0 to 255 once. Splitting the bodies produces only ten unique patches. Their visual transcription in sorted pixel order is shown below.

The QR link identifies OpenAI's original DALL·E discrete decoder. It has 8,192 possible tokens. A four-digit decimal number per tile fits this range. Sorting by header and placing the numbers in row-major order gives a 16 × 16 latent map. The model expands it to 128 × 128 RGB. The code pins the decoder URL and SHA-256, uses restricted PyTorch loading and implements the forward operations from [OpenAI DALL·E](https://github.com/openai/DALL-E/blob/master/dall_e/decoder.py) and [its utilities](https://github.com/openai/DALL-E/blob/master/dall_e/utils.py).""")
module('bonus')
code("""qr_id, = np.flatnonzero(labels == 'qr')
print('QR row', qr_id, read_qr(x[qr_id]))
tiles = x[labels == 'tile']
templates, grid = read_tiles(tiles)
gallery({'QR and tiles': np.concatenate([x[[qr_id]], tiles[:7]])})
gallery({'Templates': templates}, 10)
print('Digits in display order: 9 7 4 1 8 5 0 3 2 6')
print('Grid', grid.shape, 'range', grid.min(), grid.max())""")
code("""from PIL import Image
cache = Path(os.environ.get('EMNIST_DECODER', Path.home()/'.cache/emnist/decoder.pkl'))
picture = decode(grid, cache)
Image.fromarray(picture).save(out/'bonus.png')
plt.figure(figsize=(4,4))
plt.imshow(picture)
plt.axis('off')
plt.show()""")
md("""The decoded image shows a fluffy animal in a red Santa hat against warm lights. The coherent scene supports the inferred digit order and layout. The picture is too soft to identify the species confidently.""")
nb.write(book, 'ThevarajaBaumelouMeyer.ipynb')
