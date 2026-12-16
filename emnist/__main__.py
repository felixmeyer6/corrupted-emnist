"""Run the archive analysis from the command line."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .detect import load
from .recover import recover, rebuild
from .evaluate import experiment
from .bonus import read_qr, read_tiles, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--bonus', action='store_true', help='Download verified decoder if absent')
    parser.add_argument('--decoder', type=Path, default=Path.home()/'.cache/emnist/decoder.pkl')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    x = load(args.archive)
    labels, first, base, sources, gap = recover(x)
    clean, origin = rebuild(x, labels, base, sources)
    scores, metrics, losses, families = experiment(x, base)
    np.savez_compressed(out/'rebuilt.npz', all_imagesfinal=clean, origin=origin)
    np.savez_compressed(out/'audit.npz', labels=labels, first=first, sources=sources,
                        gap=gap, scores=scores)
    report = dict(counts={k: int((labels == k).sum()) for k in np.unique(labels)},
                  exact_repeats=int((first != np.arange(len(x))).sum()),
                  families=families, rebuilt=len(clean), metrics=metrics, losses=losses)
    if args.bonus:
        report['qr'] = read_qr(x[labels == 'qr'][0])
        _, grid = read_tiles(x[labels == 'tile'])
        Image.fromarray(decode(grid, args.decoder)).save(out/'bonus.png')
    summary = json.dumps(report, indent=2)
    (out/'report.json').write_text(summary+'\n')
    print(summary)


if __name__ == '__main__':
    main()
