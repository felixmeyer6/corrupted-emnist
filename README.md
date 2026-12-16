# Corrupted EMNIST · Part 2

The pre-run [notebook](Part2.ipynb) contains the investigation, figures, executable code and AI disclosure. It can run independently of this repository. For the course submission, rename it with the concatenated group surnames. The input archive, model cache and generated data stay outside Git.

## Run locally

Use Python 3.11–3.13 and several GB of available RAM. The full run was tested on CPU with Python 3.13 and PyTorch 2.10. No clean EMNIST or MNIST files are needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m emnist ~/Downloads/all_imagesfinal.npz --out results --bonus
```

Omit `--bonus` for offline analysis. The bonus verifies the QR payload and retrieves the original [OpenAI DALL·E decoder](https://cdn.openai.com/dall-e/decoder.pkl) into `~/.cache/emnist/decoder.pkl`. It checks the SHA-256 before restricted PyTorch loading. To reuse a local copy, pass `--decoder PATH` or set `EMNIST_DECODER` for the notebook. The decoder is used only for the hidden picture.

## Read the results

| File in results/ | Contents |
| --- | --- |
| rebuilt.npz | 121,599 uint8 images in `all_imagesfinal` and their input indices in `origin` |
| audit.npz | One row per input, with inferred group, duplicate links, source matches and scores |
| report.json | CLI counts, loss history and simulated detection and recovery metrics |
| bonus.png | Decoded picture from 256 indexed tiles |

Audit indices start at zero. `labels` are rule-based hypotheses. `first` maps ordinary repeats to their earliest instance. `sources` holds up to two original archive indices per row, with −1 for missing entries. For blends, both components must sum to twice the observation. Gaussian matches are estimates, with larger finite `gap` indicating better likelihood separation. `scores` contains autoencoder MSE and negative Isolation Forest score, in that order. Higher values indicate greater suspicion.

The rebuilt set retains 121,596 distinct ordinary candidates and three locally inverted padded images. Translated versions are retained. The 7,948 exact repeats may include natural duplicates. Recovered sources already present are counted once. Twelve unresolved observations and the 257 payload images are excluded. The rebuild is a conservative estimate and does not restore unknown class frequencies or original ordering.

In controlled injections, clipped Gaussian recovery matched 95 of 100 originals exactly. The other four simulated transformations were reversed in all 100 trials each. These retrieval results assume the source exists in the bank. See the notebook for the held-out protocol, detector comparison and limitations.

## Maintain the notebook

Edit the functions in `emnist/` and the narrative in `build_notebook.py`. The generator embeds the modules directly so the submitted file needs no local imports. Regeneration clears outputs. Execute again using a kernel with the installed dependencies and the archive in the working directory or Downloads.

```sh
python build_notebook.py
python -m pip install nbconvert
python -m ipykernel install --user --name emnist-part2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=emnist-part2 --ExecutePreprocessor.timeout=300 Part2.ipynb
```

## Assistance and sources

I used OpenAI Codex as a coding agent for our group project. Under human supervision, the agent wrote parts of the code, proposed detection and recovery methods, ran experiments and helped draft the analysis and notebook. The decoder operations follow OpenAI's [decoder](https://github.com/openai/DALL-E/blob/master/dall_e/decoder.py) and [utilities](https://github.com/openai/DALL-E/blob/master/dall_e/utils.py). The tile templates came from the supplied archive.
