#!/usr/bin/env python3
"""Build leak-free filter tables for a split directory that only ships `to_skip`.

`to_skip.pickle` is built from TRAIN+VALID+TEST, so using it while selecting
coefficients on VALID leaks TEST answers into the selection (reviewer P0-1:
22.74% of GDELT public VALID directions are affected).  `dsr_repro` fixes this
for the D-clean splits by writing `validation_filter.pickle` (TRAIN+VALID) and
`test_filter.pickle` (TRAIN+VALID+TEST); the public GDELT directory never got
them, because it still has cross-split duplicates and therefore cannot go
through `code/backbone/prepare.py` (which asserts uniqueness and disjointness).

This script does the filter construction only.  It does not touch the splits.

    python scripts/build_public_filters.py --data data/GDELT_public
    # -> data/GDELT_public/validation_filter.pickle
    #    data/GDELT_public/test_filter.pickle
    #    data/GDELT_public/metadata_filters.json   (counts + sha256)

Sanity check afterwards: `--check` compares the three tables and prints how
many VALID directions would have had an extra answer removed by `to_skip`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(p: Path):
    with p.open("rb") as fh:
        return pickle.load(fh)


def build(arrays, n_rel: int):
    """Same structure as code/backbone/common.py::filters (rhs/lhs, sorted lists)."""
    from collections import defaultdict

    out = {"rhs": defaultdict(set), "lhs": defaultdict(set)}
    for a in arrays:
        for s, r, o, t in a:
            out["rhs"][(int(s), int(r), int(t))].add(int(o))
            out["lhs"][(int(o), int(r) + n_rel, int(t))].add(int(s))
    return {d: {k: sorted(v) for k, v in x.items()} for d, x in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="only verify what exists")
    args = ap.parse_args()

    dd = args.data
    train = read(dd / "train.pickle")
    valid = read(dd / "valid.pickle")
    test = read(dd / "test.pickle")
    n_rel = int(max(train[:, 1].max(), valid[:, 1].max(), test[:, 1].max()) + 1)
    print(f"[build] n_rel={n_rel} train={len(train)} valid={len(valid)} test={len(test)}")

    if not args.check:
        for name, parts in (("validation_filter", [train, valid]),
                            ("test_filter", [train, valid, test])):
            tbl = build(parts, n_rel)
            with (dd / f"{name}.pickle").open("wb") as fh:
                pickle.dump(tbl, fh)
            print(f"[build] wrote {name}.pickle  "
                  f"rhs_keys={len(tbl['rhs'])} lhs_keys={len(tbl['lhs'])}")
        meta = {
            "n_rel": n_rel,
            "counts": {k: len(v) for k, v in (("train", train), ("valid", valid), ("test", test))},
            "sha256": {n: sha256(dd / f"{n}.pickle")
                       for n in ("train", "valid", "test",
                                 "validation_filter", "test_filter")},
            "note": "validation_filter = TRAIN+VALID, test_filter = TRAIN+VALID+TEST; "
                    "splits keep their original cross-split duplicates.",
        }
        (dd / "metadata_filters.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[build] wrote metadata_filters.json")

    # ---- check: how much would to_skip have leaked into VALID selection ----
    vf = read(dd / "validation_filter.pickle")
    tf = read(dd / "test_filter.pickle")
    skip = read(dd / "to_skip.pickle")
    hit = 0
    for side, q in (("rhs", valid), ("lhs", valid)):
        for s, r, o, t in q:
            key = (int(s), int(r), int(t)) if side == "rhs" else (int(o), int(r) + n_rel, int(t))
            a = set(skip[side].get(key, ()))
            b = set(vf[side].get(key, ()))
            if a - b:
                hit += 1
    n_dir = 2 * len(valid)
    print(f"[check] VALID directions whose answer set differs between "
          f"to_skip and validation_filter: {hit}/{n_dir} ({100.0 * hit / n_dir:.2f}%)")
    print("[check] test_filter is a superset of validation_filter: "
          f"{all(set(tf[d].get(k, ())) >= set(v) for d in ('rhs', 'lhs') for k, v in vf[d].items())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
