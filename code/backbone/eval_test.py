"""Evaluate a finished backbone run on TEST (both directions, filtered).

Reports two filter tables because they answer different questions:
  * test_filter  = TRAIN+VALID+TEST  (the literature protocol: TCompoundE's own
                   process_*.py builds to_skip from all three splits) -> comparable
                   with published numbers.
  * to_skip      = the legacy table shipped with the released data.

Usage:
  python eval_test.py --data data --dataset ICEWS14 \
      --run runs/tcompounde_paper_ICEWS14_seed0 --out results/local/paper_hp/ICEWS14_s0_test.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

from common import read, evaluate, metrics, atomic_json, sha
from models import TeRDy, TCompoundE, build_backbone


def build_model(cfg):
    sizes = tuple(cfg["sizes"])
    rank = cfg["hp"]["rank"]
    name = cfg.get("model", "TeRDy")
    return build_backbone(name, sizes, rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    ckpt = run / args.ckpt
    sizes = tuple(cfg["sizes"])
    nr = sizes[1] // 2

    model = build_model(cfg).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()

    dd = Path(args.data) / args.dataset
    facts = read(dd / f"{args.split}.pickle").astype("int64")
    tr = read(dd / "train.pickle").astype("int64")
    va = read(dd / "valid.pickle").astype("int64")

    result = {
        "run": str(run),
        "dataset": args.dataset,
        "model": cfg.get("model", "TeRDy"),
        "rank": cfg["hp"]["rank"],
        "hp": cfg["hp"],
        "seed": cfg["seed"],
        "split": args.split,
        "n_facts": int(len(facts)),
        "n_directions": int(2 * len(facts)),
        "ckpt": args.ckpt,
        "ckpt_sha256": sha(ckpt),
        "filters": {},
    }

    for which, arrays in [("test_filter", [tr, va, facts]), ("to_skip", None)]:
        if arrays is None:
            skip = read(dd / "to_skip.pickle")
        else:
            from common import filters
            skip = filters(arrays, nr)
        rr = evaluate(model, facts, skip, nr)
        m = metrics(rr)
        m["mean_rank"] = float(np.mean(rr))
        result["filters"][which] = m
        print(f"[{which}] " + json.dumps({k: round(v, 6) for k, v in m.items()}), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, result)


if __name__ == "__main__":
    main()
