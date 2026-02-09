#!/usr/bin/env python3
from __future__ import annotations
import argparse

from foam_hdf5 import OpenFoamBatchConverter, ConverterConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch convert foamToVTK scenarios to one HDF5.")
    parser.add_argument("--root", required=True, help="Root folder containing multiple scenario subfolders.")
    parser.add_argument("--out", required=True, help="Output HDF5 file path.")
    parser.add_argument("--no-boundary", action="store_true", help="Skip boundary*.vtp ingestion.")
    parser.add_argument("--recursive", action="store_true", help="Search scenario folders recursively.")
    args = parser.parse_args()

    config = ConverterConfig(
        root_dir=args.root,
        out_h5=args.out,
        include_boundary=not args.no_boundary,
        recursive=args.recursive,
    )

    converter = OpenFoamBatchConverter(config)
    converter.run()


if __name__ == "__main__":
    main()


'''
python3.13 main.py \
  --root /media/p1/OpenFoam/datasets \
  --out /media/p1/OpenFoam/datasets/greenhouse_all.h5

'''