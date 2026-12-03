#!/usr/bin/env python3
"""Lean CP+DR stacking: same math as `cp_dr_stack.py`, but nothing dense is
written to disk.

`cp_dr_stack.py` needs three materialised (n_q x n_ent) arrays -- backbone base,
prior `PRI`, and a neighbour cache -- which on ICEWS05-15 is 3.9 GB + 3.9 GB +
7.7 GB per split, i.e. ~24 GB for one combo pair.  That is what filled the 30 GB
overlay during the six-combination ablation.

Here the backbone scores and the CP prior are recomputed chunk-by-chunk on the
GPU (both are cheap), and only the neighbour cache is read from disk:

    b_q(o)   = log softmax( f_theta(q, o) )
    z_cp,q   = (log1p(PRI_q) - mu_q) / (sigma_q + 1e-6)          --cp_mode std
    z_dr,q   = log(max(p_dr,q, 1e-12))                            (top-k vote)
    F_q(o)   = b_q(o) + g1 * z_cp,q(o) + g2 * z_dr,q(o)

Selection protocol is unchanged: V1 = first half of an rng(0) permutation of the
split's facts (duplicated over the rhs/lhs blocks), gammas picked on VALID-1.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402
from cache_scores import build_history, raw_prior  # noqa: E402

EPS = 1e-12


class Acc:
    def __init__(self):
        self.s = {k: 0.0 for k in ("all", "v1", "v2")}
        self.c = {k: 0 for k in ("all", "v1", "v2")}

    def add(self, rk, v1_chunk):
        r = 1.0 / rk.astype(np.float64)
        self.s["all"] += float(r.sum())
        self.c["all"] += len(r)
        for key, mask in (("v1", v1_chunk), ("v2", ~v1_chunk)):
            self.s[key] += float(r[mask].sum())
            self.c[key] += int(mask.sum())

    def result(self):
        return {k: self.s[k] / self.c[k] for k in self.s}


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def cp_evidence(pri, mode, norm):
    p = np.maximum(pri.astype(np.float64), 0.0)
    if mode == "logp":
        if norm == "rowsum":
            p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return np.log(np.maximum(p, EPS))
    if mode == "std":
        L = np.log1p(p)
        mu = L.mean(axis=1, keepdims=True)
        sd = L.std(axis=1, keepdims=True)
        return (L - mu) / (sd + 1e-6)
    raise ValueError(mode)


def dr_evidence(sim, val, n_ent, k, tau):
    logits = sim[:, :k] / tau
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    p = np.zeros((sim.shape[0], n_ent), dtype=np.float32)
    np.add.at(p, (np.arange(sim.shape[0])[:, None].repeat(k, 1), val[:, :k]), w)
    return np.log(np.maximum(p.astype(np.float64), EPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--backbone", required=True, choices=['TeRDy', 'TCompoundE', 'TNTComplEx'])
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--cp_mode", default="std", choices=["logp", "std"])
    ap.add_argument("--cp_norm", default="rowsum", choices=["rowsum", "none"])
    ap.add_argument("--cp_tau", type=float, default=30.0)
    ap.add_argument("--cp_beta", type=float, default=64.0)
    ap.add_argument("--dr_configs", default="512:0.05")
    ap.add_argument("--g1", default="0")
    ap.add_argument("--g2", default="0")
    ap.add_argument("--cells", default="")
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="")
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TeRDy, TCompoundE, build_backbone

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q, n = len(queries), len(facts)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # Sizes must come from the run's own config: the model's relation table has 2R
    # rows (forward + inverse) and its time table may be pinned to the training set's
    # horizon, so re-deriving them from the split silently breaks TCompoundE
    # (`size mismatch for embeddings.1.weight`).
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    sizes = tuple(int(s) for s in cfg["sizes"])
    # `infer_sizes` returns R (forward relation count), and `make_queries` puts the
    # inverse block at ids >= R, so the split point is R itself. Dividing by two here
    # was a leftover from an older `infer_sizes` that returned 2R; with R=20 (GDELT)
    # it made every forward relation with id >= 10 look up the inverse history table.
    assert sizes[1] == 2 * n_rel, f"relation table {sizes[1]} != 2R {2 * n_rel}"
    n_base = n_rel  # R; raw_prior splits the lhs block at r >= R
    n_ts = sizes[3]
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

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    specs = [tuple(float(x) for x in s.split(":")) for s in args.dr_configs.split(",")]
    g1s = [float(x) for x in args.g1.split(",")]
    g2s = [float(x) for x in args.g2.split(",")]
    if args.cells:
        cells = [tuple(float(x) for x in c.split(",")) for c in args.cells.split(";") if c.strip()]
    else:
        cells = [(a, b) for a in g1s for b in g2s]

    t0 = time.perf_counter()
    acc_b = Acc()
    ev_acc = {s: Acc() for s in specs}
    cell_acc = {(spec, c): Acc() for spec in specs for c in cells}

    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            base = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()
            pri = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                            qc[:, 3].astype(np.int64), hist, n_base, n_ent,
                            args.cp_tau, args.cp_beta)
            v1c = v1q[c0:c1]
            acc_b.add(T.filtered_ranks(base, qc, flt, n_rel), v1c)
            b = log_softmax(base)
            zc = cp_evidence(pri, args.cp_mode, args.cp_norm)
            for spec in specs:
                k, tau = int(spec[0]), float(spec[1])
                e = dr_evidence(sim[c0:c1], val[c0:c1], n_ent, k, tau)
                ev_acc[spec].add(T.filtered_ranks(e.copy(), qc, flt, n_rel), v1c)
                for cell in cells:
                    g1, g2 = cell
                    cell_acc[(spec, cell)].add(
                        T.filtered_ranks(b + g1 * zc + g2 * e, qc, flt, n_rel), v1c)
                del e
            del base, b, zc, pri
            print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    b_res = acc_b.result()
    print(f"[base] all={b_res['all']:.7f} v1={b_res['v1']:.7f} v2={b_res['v2']:.7f}", flush=True)

    rec = {
        "label": args.label, "dataset": args.data.name, "split": args.split,
        "form": "F = b + g1*z_cp + g2*log(eps+p_dr)  [lean, nothing dense on disk]",
        "protocol": {
            "eps": EPS, "cp_mode": args.cp_mode, "cp_norm": args.cp_norm,
            "cp_tau": args.cp_tau, "cp_beta": args.cp_beta,
            "v1": "rng(0) permutation of facts, first n//2 (V1), duplicated over rhs/lhs blocks",
            "filter": f"{flt_name}.pickle via tkg_knn.filtered_ranks, both directions",
            "q_stride": args.q_stride,
            "selection": "picked on VALID-1 MRR only; V2/TEST report-only",
        },
        "base": b_res, "configs": [],
    }

    best = single_cp = single_dr = None
    for spec in specs:
        ev = ev_acc[spec].result()
        rows = []
        for cell in cells:
            r = cell_acc[(spec, cell)].result()
            g1, g2 = cell
            rows.append({"g1": g1, "g2": g2, "all": r["all"], "v1": r["v1"], "v2": r["v2"],
                         "dAll": r["all"] - b_res["all"],
                         "dV1": r["v1"] - b_res["v1"], "dV2": r["v2"] - b_res["v2"]})
        pick = max(rows, key=lambda x: (x["v1"], x["v2"], x["all"], -(x["g1"] + x["g2"])))
        cp_rows = [r for r in rows if r["g2"] == 0.0 and r["g1"] > 0.0]
        dr_rows = [r for r in rows if r["g1"] == 0.0 and r["g2"] > 0.0]
        cp_best = max(cp_rows, key=lambda x: (x["v1"], x["v2"], x["all"])) if cp_rows else None
        dr_best = max(dr_rows, key=lambda x: (x["v1"], x["v2"], x["all"])) if dr_rows else None
        rec["configs"].append({"k": int(spec[0]), "tau": spec[1], "ev": ev, "grid": rows,
                               "picked": pick, "cp_only_best": cp_best, "dr_only_best": dr_best})
        print(f"  k={int(spec[0])} tau={spec[1]} ev={ev['all']:.7f} picked "
              f"g1={pick['g1']:g} g2={pick['g2']:g} all={pick['all']:.7f} "
              f"dV1={pick['dV1']:+.7f} dV2={pick['dV2']:+.7f}", flush=True)
        if best is None or pick["v1"] > best["pick"]["v1"]:
            best = {"config": spec, "pick": pick, "cp_only": cp_best, "dr_only": dr_best}
        if cp_best is not None and (single_cp is None or cp_best["v1"] > single_cp["row"]["v1"]):
            single_cp = {"config": spec, "row": cp_best}
        if dr_best is not None and (single_dr is None or dr_best["v1"] > single_dr["row"]["v1"]):
            single_dr = {"config": spec, "row": dr_best}

    best_single = (single_cp if (single_cp and (not single_dr or
                                                single_cp["row"]["v1"] >= single_dr["row"]["v1"]))
                   else single_dr)
    rec["picked"] = {"config": [int(best["config"][0]), best["config"][1]],
                     "g1": best["pick"]["g1"], "g2": best["pick"]["g2"],
                     "all": best["pick"]["all"], "v1": best["pick"]["v1"],
                     "v2": best["pick"]["v2"],
                     "delta_vs_base": {"all": best["pick"]["dAll"], "v1": best["pick"]["dV1"],
                                       "v2": best["pick"]["dV2"]}}
    rec["best_single"] = ({"source": "cp" if best_single is single_cp else "dr",
                           "config": [int(best_single["config"][0]), best_single["config"][1]],
                           "g1": best_single["row"]["g1"], "g2": best_single["row"]["g2"],
                           "all": best_single["row"]["all"], "v1": best_single["row"]["v1"],
                           "v2": best_single["row"]["v2"],
                           "delta_vs_base": {"all": best_single["row"]["dAll"],
                                             "v1": best_single["row"]["dV1"],
                                             "v2": best_single["row"]["dV2"]}}
                          if best_single else None)
    # A single `--cells g1,g2` run (no g1=0 / g2=0 arms) has no single-source cell,
    # so these three fields are legitimately absent.
    rec["delta_vs_best_single"] = ({"all": best["pick"]["all"] - best_single["row"]["all"],
                                    "v1": best["pick"]["v1"] - best_single["row"]["v1"],
                                    "v2": best["pick"]["v2"] - best_single["row"]["v2"]}
                                   if best_single else None)
    rec["cp_only_best"] = ({"config": [int(single_cp["config"][0]), single_cp["config"][1]],
                            **{k: single_cp["row"][k] for k in ("g1", "g2", "all", "v1", "v2")}}
                           if single_cp else None)
    rec["dr_only_best"] = ({"config": [int(single_dr["config"][0]), single_dr["config"][1]],
                            **{k: single_dr["row"][k] for k in ("g1", "g2", "all", "v1", "v2")}}
                           if single_dr else None)
    rec["n_q"] = n_q
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[out] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
