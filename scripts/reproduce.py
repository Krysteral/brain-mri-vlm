"""Recompute the report from saved runs without loading a model."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.report import reproduce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/report'))
    parser.add_argument('--figures', action='store_true', help='also rebuild the plots and extract the example images')
    args = parser.parse_args()
    config, runs, stages = reproduce(args.output)
    if args.figures:
        from src.figures import render
        render(args.output, config, runs, stages)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
