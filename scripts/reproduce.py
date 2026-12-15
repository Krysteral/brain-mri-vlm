"""Recompute the report from saved runs without loading a model."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.report import reproduce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/report'))
    args = parser.parse_args()
    reproduce(args.output)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
