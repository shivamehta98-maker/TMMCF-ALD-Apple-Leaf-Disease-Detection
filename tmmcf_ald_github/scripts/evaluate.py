#!/usr/bin/env python
"""Evaluate a saved TMMCF-ALD checkpoint."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse

from tmmcf_ald.evaluate import evaluate_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.metadata, args.image_root, args.output_dir, args.batch_size, args.num_workers)
    print(result)


if __name__ == "__main__":
    main()
