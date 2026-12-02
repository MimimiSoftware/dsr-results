#!/usr/bin/env python3
"""Leak-free re-selection and frozen evaluation of the four DSR arms.

Why this exists (2026-11-11 audit, reviewer P0-1/P0-2)
-----------------------------------------------------
Every older script read `to_skip.pickle`, which is byte-identical to
`test_filter.pickle` (TRAIN+VALID+TEST answers).  VALID selection therefore saw
TEST answers: 2.09% / 1.79% / 13.50% of VALID queries on ICEWS14 / ICEWS05-15 /
GDELT had at least one extra answer removed.  The backbone is untouched
(`train_clean.py` filters with `validation_filter.pickle`), so only the
selection pass has to be redone.

The four arms are selected *independently* (this is what the ablation table
needs, and it is the difference to the earlier joint-grid marginal arms):

    cp    F = b + g1 * z_cp
    dr    F = b + g2 * z_dr
    both  F = b + g1 * z_cp + g2 * z_dr
    pure  F = z_dr                      (retrieval only, no backbone term)

Two modes
---------
* `--split valid` (no `--picks`): grid over `--configs` x `--cp_g1` x `--dr_g2`,
  argmax of V1 MRR per arm, writes `picks`.
* `--split test --picks <valid.json>`: evaluates only those frozen picks on
  TEST with `test_filter.pickle`.  With `--dump_ranks` it also writes a npz that
  carries `fact_id / direction / target` next to every rank, so paired
  statistics can never silently compare two different query orders.

Example
-------
    python clean_eval.py --data data/ICEWS14 --runtime code/backbone \
        --run runs/TeRDy_ICEWS14_seed0 --backbone TeRDy --rank 6000 \
        --split valid --nb work/clean_ICEWS14_TeRDy_valid.npz \
        --configs 512:0.05 --out results/local/clean/ICEWS14_TeRDy_valid.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402
from cache_scores import build_history, raw_prior  # noqa: E402
from cp_dr_lean import Acc, cp_evidence, dr_evidence, log_softmax  # noqa: E402

ARMS = ("cp", "dr", "both", "pure")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backbone", required=True, choices=['TeRDy', 'TCompoundE', 'TNTComplEx'])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto", choices=list(T.FILTER_CHOICES))
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--configs", default="512:0.05")
    ap.add_argument("--cp_g1", default="0,0.002,0.005,0.02,0.1,0.5,2,5")
    ap.add_argument("--dr_g2", default="0,0.1,0.2,0.3,1,3,10,40")
    ap.add_argument("--cp_tau", type=float, default=30.0)
    ap.add_argument("--cp_beta", type=float, default=64.0)
    ap.add_argument("--cp_mode", default="std", choices=["std", "logp"])
    ap.add_argument("--cp_norm", default="rowsum", choices=["rowsum", "none"])
    ap.add_argument("--arms", default="cp,dr,both,pure")
    ap.add_argument("--picks", type=Path, default=None)
    ap.add_argument("--dump_ranks", action="store_true")
    ap.add_argument("--shuffle_values", action="store_true",
                    help="control arm: permute neighbour *values* across queries "
                         "(rng(123)), keeping each query's own sim row and top-k "
                         "support -- proves the gain comes from the key->value "
                         "correspondence, not from score smoothing")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def build_candidates(arms, specs, g1s, g2s, picks):
    """Return [(arm, (k, tau), g1, g2)] -- the exact cells to evaluate."""
    if picks is not None:
        out = []
        for a in arms:
            p = picks[a]
            out.append((a, (float(p["k"]), float(p["tau"])),
                        float(p["g1"]), float(p["g2"])))
        return out
    out = []
    for spec in specs:
        if "both" in arms:
            out += [("both", spec, g1, g2) for g1 in g1s for g2 in g2s]
        if "cp" in arms:
            out += [("cp", spec, g1, 0.0) for g1 in g1s if g1 > 0]
        if "dr" in arms:
            out += [("dr", spec, 0.0, g2) for g2 in g2s if g2 > 0]
        if "pure" in arms:
            out += [("pure", spec, 0.0, 0.0)]
    return out


def main():
    args = parse_args()
    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TCompoundE, TeRDy, build_backbone

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        assert a in ARMS, f"unknown arm {a}"

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q, n = len(queries), len(facts)

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    sizes = tuple(int(s) for s in cfg["sizes"])
    assert sizes[1] == 2 * n_rel, f"relation table {sizes[1]} != 2R {2 * n_rel}"
    n_base = n_rel

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)
    hist = build_history(train)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    assert len(sim) == n_q, f"nb rows {len(sim)} != n_q {n_q}"
    if args.shuffle_values:
        vperm = np.random.default_rng(123).permutation(val.shape[0])
        val = val[vperm]
        print("[shuffle] neighbour values permuted across queries (rng 123)",
              flush=True)

    specs = [tuple(float(x) for x in s.split(":")) for s in args.configs.split(",")]
    g1s = [float(x) for x in args.cp_g1.split(",")]
    g2s = [float(x) for x in args.dr_g2.split(",")]
    picks = None
    if args.picks is not None:
        picks = json.loads(args.picks.read_text(encoding="utf-8"))["picks"]
    cands = build_candidates(arms, specs, g1s, g2s, picks)

    need_cp = any(c[0] in ("cp", "both") for c in cands)
    need_dr = any(c[0] in ("dr", "both", "pure") for c in cands)
    spec_set = sorted({c[1] for c in cands})
    print(f"[plan] {len(cands)} cells over {len(spec_set)} (k,tau); "
          f"cp={need_cp} dr={need_dr}; filter={flt_name}", flush=True)

    accs = {c: Acc() for c in cands}
    acc_b = Acc()
    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    dump = {c: [] for c in cands} if args.dump_ranks else None
    ranks_base = [] if args.dump_ranks else None

    t0 = time.perf_counter()
    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            base = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()
            v1c = v1q[c0:c1]

            rk_b = T.filtered_ranks(base, qc, flt, n_rel)
            acc_b.add(rk_b, v1c)
            if dump is not None:
                ranks_base.append(rk_b)

            b = log_softmax(base) if (need_cp or need_dr) else None
            zc = None
            if need_cp:
                pri = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                                qc[:, 3].astype(np.int64), hist, n_base, n_ent,
                                args.cp_tau, args.cp_beta)
                zc = cp_evidence(pri, args.cp_mode, args.cp_norm)
                del pri
            per_spec = {}
            if need_dr:
                for spec in spec_set:
                    k, tau = int(spec[0]), float(spec[1])
                    per_spec[spec] = dr_evidence(sim[c0:c1], val[c0:c1],
                                                 n_ent, k, tau)

            for c in cands:
                arm, spec, g1, g2 = c
                e = per_spec.get(spec)
                if arm == "pure":
                    s = e.copy()
                elif arm == "cp":
                    s = b + g1 * zc
                elif arm == "dr":
                    s = b + g2 * e
                else:
                    s = b + g1 * zc + g2 * e
                rk = T.filtered_ranks(s, qc, flt, n_rel)
                accs[c].add(rk, v1c)
                if dump is not None:
                    dump[c].append(rk)
            del base, b, zc, per_spec
            print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    b_res = acc_b.result()
    print(f"[base] all={b_res['all']:.7f} v1={b_res['v1']:.7f} v2={b_res['v2']:.7f}",
          flush=True)

    rows = {a: [] for a in arms}
    for c in cands:
        arm, spec, g1, g2 = c
        rows[arm].append({"k": int(spec[0]), "tau": float(spec[1]),
                          "g1": g1, "g2": g2, **accs[c].result()})

    picked = {}
    for a in arms:
        best = max(rows[a], key=lambda x: x["v1"])
        picked[a] = {k: best[k] for k in ("k", "tau", "g1", "g2", "v1", "all")}
        print(f"[pick] {a:5s} k={best['k']} tau={best['tau']} g1={best['g1']} "
              f"g2={best['g2']} v1={best['v1']:.7f} all={best['all']:.7f}", flush=True)

    # fact identity for every emitted rank
    fact_id = np.concatenate([np.arange(n), np.arange(n)]).astype(np.int64)
    direction = np.concatenate([np.zeros(n, np.int8), np.ones(n, np.int8)])
    target = queries[:, 2].astype(np.int64)

    tag = args.label or f"{args.data.name}_{args.backbone}"
    if args.dump_ranks:
        assert picks is not None or len(cands) == len(set(
            (c[0], c[1], c[2], c[3]) for c in cands))
        out_npz = args.out.with_name(args.out.stem + "_ranks.npz")
        payload = {
            "fact_id": fact_id, "direction": direction, "target": target,
            "base": np.concatenate(ranks_base).astype(np.int32),
            "n_facts": np.int64(n), "q_stride": np.int64(args.q_stride),
            "checkpoint_id": np.array(str(args.run)),
        }
        for name, c in zip([f"{c[0]}|{int(c[1][0])}|{c[1][1]}|{c[2]}|{c[3]}" for c in cands],
                           cands):
            payload[f"rank::{name}"] = np.concatenate(dump[c]).astype(np.int32)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, **payload)
        print(f"[ranks] {out_npz} ({len(cands)} arms x {n_q} queries)", flush=True)

    rec = {
        "label": tag, "dataset": args.data.name, "split": args.split,
        "backbone": args.backbone, "rank": args.rank, "n_q": n_q,
        "q_stride": args.q_stride, "run": str(args.run),
        "protocol": {
            "filter": f"{flt_name}.pickle via tkg_knn.filtered_ranks, both directions",
            "v1": "rng(0) permutation of facts, first n//2 (V1), duplicated rhs/lhs",
            "selection": "per-arm argmax of V1 MRR; TEST re-uses the frozen pick",
            "cp_tau": args.cp_tau, "cp_beta": args.cp_beta,
            "cp_mode": args.cp_mode, "cp_norm": args.cp_norm,
            "shuffle_values": bool(args.shuffle_values),
        },
        "base": b_res,
        "arms": {a: rows[a] for a in arms},
        "picks": picked,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[out] {args.out}", flush=True)
    print(f"CLEAN_EVAL_DONE {time.strftime('%F %T')} "
          f"elapsed={(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
