# Recovering corrupted EMNIST

EMNIST is a collection of handwritten characters. For this project, we received **131,057 greyscale images**, each 32 × 32 pixels. Someone had altered part of the collection. We had no labels, no list of changes and no permission to use clean EMNIST or MNIST images.

Our task was to find the anomalies using at least two unsupervised methods, work out what had happened, recover as many images as we could and evaluate the results.

[Open the pre-run notebook](ThevarajaBaumelouMeyer.ipynb) to see the experiments and images without installing anything.

## What we found

The same handwriting kept turning up. In fact, every image in the first 2,000 rows and the last 1,000 rows also appeared somewhere in the middle. That gave us a way to check whether a damaged letter had an intact copy elsewhere in the file.

In some cases we needed **two** other images. Take row 2,336 below. Averaging the two images on the right reproduces every pixel on the left. We found an exact pair for **245 of 248 suspected blends**.

![A blended character in row 2,336 and its two matching source images in rows 74,862 and 120,281](docs/blend.png)

We found five main patterns. The counts below come from inspecting the supplied archive. Without labels, some of the explanations remain uncertain.

| What we saw | Images | How we checked |
| --- | ---: | --- |
| Dark writing on a white background | 241 | Reversing the brightness gave an exact match elsewhere for all 241. |
| A solid white rectangle covering part of a letter | 249 | In 246 cases, another image agreed everywhere outside the rectangle. The hidden strokes remain uncertain. |
| An unusually bright background | 244 | For all 244, we found a source consistent with adding 5 to 94 grey levels per pixel and capping the result at 255. |
| Two letters superimposed | 248 | We verified 245 pairs by averaging the two source images. |
| Heavy noise obscuring the letter | 265 | We ranked possible sources by how likely they were to produce the noisy pixels. These matches are estimates. |

We also found nine images with black padding. We inverted the interior of three and left six noisy ones unresolved. Another 257 outliers didn't fit the main patterns, so we set them aside.

### Why the rebuilt file is smaller

Of the 129,544 images that passed our checks, 7,948 were exact repeats. We kept each distinct image once, including versions shifted by a few pixels. We then added the three letters recovered from padded images. That left **121,599 images**.

When we found an intact source elsewhere in the archive, it was already in the rebuilt file. Counting it again would give that letter extra weight. We left **12 cases unresolved** across the five patterns and the padded images (three rectangles, three blends and six noisy images). The rebuilt file cannot tell us the original class frequencies or ordering.

## How we tested our approach

We trained two detectors on the same 24,000 unlabelled images. The **autoencoder** compresses each image into 48 numbers and tries to draw it again. A large reconstruction error raises its anomaly score. The **Isolation Forest** looks for unusual combinations of measurements such as border brightness, ink coverage and the fraction of pixels with non-integer values.

Both models rank suspicious images. We used the pixel checks above to decide which changes we could reverse. A high score alone could just mean someone wrote a letter in an unusual way.

### A test where we knew the answers

We took 100 apparently ordinary images and applied each of the five changes ourselves. Each test included 2,000 additional images as controls. We kept the test handwriting and shifted copies out of detector training. For recovery, we deliberately left the intact originals among more than 120,000 candidates.

Average precision (AP) measures how well a detector moves altered images to the top of its list. Higher is better. A random ranking here scores about 0.048. The last column counts how often we recovered the original pixels exactly in these **simulations**.

| Simulated change | Autoencoder AP | Isolation Forest AP | Exact recoveries |
| --- | ---: | ---: | ---: |
| Inverted brightness | 0.921 | 1.000 | 100/100 |
| White rectangle | 0.595 | 0.994 | 100/100 |
| Added brightness noise | 0.774 | 1.000 | 100/100 |
| Blended letters | 0.045 | 0.894 | 100/100 |
| Heavy Gaussian noise | 1.000 | 1.000 | 95/100 |

The biggest difference was on blends. Averaging softens strokes, so the autoencoder could often redraw a blend with little error. The forest had a useful clue in the half-integer pixel values left by averaging. Rounding those pixels could make the task harder.

Heavy noise was easy to detect but harder to undo. Recovery reduced the root mean squared pixel error from **115.1 to 6.4** on a scale of 0 to 255. These tests measure how well we can find an existing source. We don't know how often the true source was missing in the supplied archive.

## Run it yourself

You'll need the course file `all_imagesfinal.npz`, Python 3.11–3.13 and several GB of RAM. We tested on CPU with Python 3.13 and PyTorch 2.10. The dataset and generated archives stay out of Git.

**Notebook.** Place the archive next to the notebook or in Downloads. Run the cells in order using a kernel with the dependencies below. The notebook includes all the analysis code.

**Command line.** From the repository root, run the following commands. Adjust the archive path if needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m emnist ~/Downloads/all_imagesfinal.npz --out results
```

| Output | What to use it for |
| --- | --- |
| `results/rebuilt.npz` | Load the rebuilt images from `all_imagesfinal`. Each entry in `origin` points to the corresponding input row. |
| `results/audit.npz` | Trace an individual image back to its proposed sources and inspect both detector scores. |
| `results/report.json` | Read the counts, training losses and simulation results from the CLI. |

<details>
<summary>How to read the audit file</summary>

All indices start at zero. The audit has one entry per input row.

- `labels` gives the inferred group. `ordinary` means the image passed our checks.
- `first` points to the first occurrence of an exact ordinary duplicate.
- `sources` holds up to two source indices. A value of −1 means no source was recorded in that slot.
- `gap` measures how far ahead the best Gaussian match was of the runner-up. It is not a probability.
- `scores` contains autoencoder reconstruction error followed by the Isolation Forest anomaly score. Higher values mean greater suspicion.

</details>

<details>
<summary>How to regenerate the standalone notebook</summary>

Edit the Python modules in [emnist](emnist/) and the narrative in [build_notebook.py](build_notebook.py). The generator embeds the modules and clears the outputs. Run the notebook again before sharing it.

```sh
python build_notebook.py
python -m pip install nbconvert
python -m ipykernel install --user --name emnist-part2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=emnist-part2 --ExecutePreprocessor.timeout=300 ThevarajaBaumelouMeyer.ipynb
```

</details>
