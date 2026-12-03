"""Export the three integer quadruple arrays from each original release archive."""
import argparse
import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = {
    "ICEWS14": ("data_ICEWS14.tar.gz", "data/ICEWS14"),
    "ICEWS05-15": ("data_ICEWS05-15.tar.gz", "data/ICEWS05-15"),
    "GDELT_PUB": ("data_GDELT_public.tar.gz", "data/GDELT_public"),
    "GDELT_DCLEAN": ("data_GDELT_dclean.tar.gz", "data/GDELT"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Directory containing the four data_*.tar.gz files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checksums = dict(reversed(line.split()) for line in (ROOT / "input-sha256.txt").read_text().splitlines())
    for name, (filename, folder) in DATA.items():
        path = args.archives / filename
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksums[filename]:
                raise ValueError(f"Release digest mismatch for {filename}")
        arrays = {}
        with tarfile.open(path) as archive:
            for part in ("train", "valid", "test"):
                with archive.extractfile(f"{folder}/{part}.pickle") as f:
                    original = np.asarray(pickle.load(f))
                integers = original.astype(np.int32)
                if original.shape != (len(original), 4) or not np.array_equal(original, integers):
                    raise ValueError(f"Expected lossless integer quadruples in {name}/{part}")
                arrays[part] = integers
        np.savez_compressed(args.output / f"{name}.npz", **arrays)
        print(name, {key: len(a) for key, a in arrays.items()})


if __name__ == "__main__":
    main()
