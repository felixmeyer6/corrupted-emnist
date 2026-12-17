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

We also found nine images with black padding. We inverted the interior of three and left six noisy ones unresolved. Another 257 images didn't fit the main patterns: they are the hidden message (see below).

### Why the rebuilt file is smaller

Of the 129,544 images that passed our checks, 7,948 were exact repeats. We kept each distinct image once, including versions shifted by a few pixels. We then added the three letters recovered from padded images. That left **121,599 images**.

When we found an intact source elsewhere in the archive, it was already in the rebuilt file. Counting it again would give that letter extra weight. We left **12 cases unresolved** across the five patterns and the padded images (three rectangles, three blends and six noisy images). The rebuilt file cannot tell us the original class frequencies or ordering.

## Which detector worked best?

We trained three models on the same 24,000 unlabelled images per run. We tuned both autoencoders on separate simulations and benchmarked only the selected versions.

- The **dense autoencoder** compresses each image to 160 numbers. For 16 epochs, it learns to undo a small amount of noise we add to the input.
- The **convolutional autoencoder** compresses each image to 96 numbers. It learns local patterns such as strokes and curves over eight epochs.
- **Isolation Forest** looks for rare combinations of four features. We check for fractional pixels, high ink coverage, sharp white patches and large areas of pure white.

After two warm-up epochs, we leave out the highest 4% of losses in each batch to limit the influence of possible anomalies. Both autoencoders flag images that are hard to reconstruct overall or have a sharp edge the model missed. We designed this edge measure to catch small rectangles.

We simulated the five changes above. Each run used 100 targets, 100 blend partners and 2,000 controls. We kept shifted copies of test letters out of training. We chose the score cutoffs on separate simulations and froze them for both tests.

The harder test used smaller rectangles, weaker noise and rounded pixel values. Inversion stayed the same. The table shows mean average precision (AP) across the five changes and three seeds. Higher is better. A random ranking scores about 0.048.

| Detector | Standard AP | Harder AP |
| --- | ---: | ---: |
| Dense autoencoder (tuned) | 0.896 | 0.856 |
| Convolutional autoencoder (tuned) | 0.904 | 0.846 |
| Isolation Forest | 1.000 | 0.811 |

**Why did the forest win the standard test?** Many changes leave simple traces. Averaging a white pixel and a black pixel gives 127.5. We deliberately gave the forest a feature that catches this. The controls also passed our earlier pixel checks, which may favour the forest.

**What changed on the harder test?** Rounding blends removed that clue. On rounded blends, the convolutional model scored 0.876 AP and the forest scored 0.063. On small rectangles, the forest scored 0.994 and the convolutional model scored 0.353.

Both tuned autoencoders ranked anomalies better on average. At the cutoffs chosen on the standard simulations, the forest still had the highest F1 (0.890). Ranking and deciding which images to flag are different tasks.

A misplaced stroke could leave all four features unchanged. A model that learns shapes might do better in that case. We cannot rank the detectors by true accuracy on the unlabelled archive.

## How well did recovery work?

We tested recovery separately with the intact originals available among over 120,000 candidates. We found all 100 originals or pairs for each of the first four changes. With heavy Gaussian noise we recovered 92 of 100 exactly. Pixel RMSE fell from 115.0 to 9.2 grey levels. These results depend on having an intact source somewhere in the file.

## What is hidden?

One of the 257 leftover images (row 50,000) is a QR code pointing to OpenAI's public [DALL·E decoder](https://cdn.openai.com/dall-e/decoder.pkl). The other 256 are tiles with an 8-bit index in their top rows and four handwritten-style digits below it. Ordering the tiles by index gives a 16 × 16 grid of numbers below 8,192, which is exactly the token grid the DALL·E decoder expects. Decoding it reveals a cat wearing a Santa hat. See Section 7 of the notebook.

## Run it yourself

You'll need the course file `all_imagesfinal.npz`, Python 3.11–3.13 and several GB of RAM. We tested with Python 3.13 and PyTorch 2.10. The convolutional model uses CUDA or Apple MPS when available and falls back to CPU. The dataset and generated archives stay out of Git.

**Notebook.** Place the archive next to the notebook or in Downloads. Run the cells in order using a kernel with the dependencies below. The notebook includes all the analysis code.

**Command line.** From the repository root, run the following commands. Adjust the archive path if needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m emnist ~/Downloads/all_imagesfinal.npz --out results --bonus
```

Omit `--bonus` to stay offline. With it, the 167 MiB decoder is downloaded once to `~/.cache/emnist/decoder.pkl` (or `--decoder PATH`; `EMNIST_DECODER` in the notebook), checked against a pinned SHA-256 and loaded with PyTorch's restricted loader. The notebook's Section 7 needs the same download.

| Output | What to use it for |
| --- | --- |
| `results/rebuilt.npz` | Load the rebuilt images from `all_imagesfinal`. Each entry in `origin` points to the corresponding input row. |
| `results/audit.npz` | Trace an individual image back to its proposed sources and inspect all three detector scores. |
| `results/report.json` | Read the counts, training losses and simulation results from the CLI. |
| `results/bonus.png` | The decoded hidden picture (with `--bonus`). |

<details>
<summary>How to read the audit file</summary>

All indices start at zero. The audit has one entry per input row.

- `labels` gives the inferred group. `ordinary` means the image passed our checks.
- `first` points to the first occurrence of an exact ordinary duplicate.
- `sources` holds up to two source indices. A value of −1 means no source was recorded in that slot.
- `gap` measures how far ahead the best Gaussian match was of the runner-up. It is not a probability.
- `scores` contains the first run’s three score columns in the order listed by `methods`. Higher values mean greater suspicion.

</details>

<details>
<summary>How to regenerate the standalone notebook</summary>

Edit the Python modules in [emnist](emnist/) and the narrative in [build_notebook.py](build_notebook.py). The generator embeds the modules and clears the outputs. Run the notebook again before sharing it.

```sh
python build_notebook.py
python -m pip install nbconvert
python -m ipykernel install --user --name emnist-part2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=emnist-part2 --ExecutePreprocessor.timeout=900 ThevarajaBaumelouMeyer.ipynb
```

</details>
