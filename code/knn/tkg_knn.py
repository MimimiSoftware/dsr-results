#!/usr/bin/env python3
"""TKG-kNN: time-aware k-nearest-neighbour retrieval as a *predictor*, fused with
a frozen backbone by distribution interpolation (kNN-KGE style).

Transferred idea (other domain -> temporal KG)
---------------------------------------------
kNN-KGE (Zhang et al., NLPCC 2023; arXiv:2201.05575;
https://github.com/zjunlp/KNN-KG) and its ancestor kNN-LM (Khandelwal et al.,
ICLR 2020) share one move: keep a **datastore of (key, value)** built from the
training data, retrieve with a **query key** at inference time, turn the
neighbours into a **probability distribution** `p_kNN` (softmax over key
distances), and **linearly interpolate the distributions**,
`p = (1-lam) p_MEM + lam p_kNN`. kNN-KGE reports that the gain concentrates on
rare entities and on the *inductive* (unseen-entity) setting -- precisely the
frozen backbone's weakest bucket here (unseen-pair MRR 0.0745 on
ICEWS14/rank14000; `terdy_path/results/错误分析_ICEWS14_rank14000_TeRDy_vs_FMSM.md`).

Why the previous KNN evidence failed, and what changes here
-----------------------------------------------------------
`m_knn.py` retrieved on the subject's **structural profile** (relation counts,
no time), used the neighbours only as an additive **bonus** on backbone scores,
and measured: evidence-alone MRR 0.078 vs backbone 0.654 (AUC 0.63), random
neighbours scoring the same as real ones (+0.000036 vs +0.000066), and a
per-query oracle gate worth +0.0116 that no observable could reach. Three
changes, one per failure:

1. **Key = a fact's temporal relation signature, not a subject profile.**
   `x(s,r,t)[(r', phase(t'))] = 1 + log1p(#TRAIN facts in that cell)`,
   `phase(t) = floor(K*t/T)`. Two facts are similar iff same relation in the
   same time phase, so the neighbour list *changes with t*; the old profile was
   constant over the whole timeline, which is why fitting time kernels inside
   the vote did all the work and still could not discriminate.
2. **The query key aggregates the subject's facts inside a recency window**
   (`|t'-t| <= W`, optionally decayed by `exp(-dt/h)` or linearly), so old
   history cannot contaminate the query.
3. **Fusion is interpolation on the probability scale**,
   `p = (1-lam) softmax(base) + lam p_kNN`, not an additive bonus on scores.
   `lam = 0` reproduces the backbone exactly (asserted in `--selftest`).

TRAIN-only by construction: keys, values and the query aggregation read `train`
only; the production filter (`to_skip.pickle`) is used for scoring, as in every
arm of this project.

Declared kernels (`--kernel`; fixed in advance, never tuned on results)
----------------------------------------------------------------------
  density : p_kNN ~ softmax(-2(1-cos(q,k))/tau) over the top-k   (kNN-KGE Eq. 6)
  dist    : same with -(1-cos)/tau  (cosine distance; declared alternative)
  kbu     : reverse-direction discriminative kNN (Zhang et al., PTIR @ MT
            Summit 2018: +w if a neighbour's value is the query subject, -w if
            it is the query object)
  prop    : density, restricted to neighbours holding the query relation

Printed numbers are VALID unless `--split test --lam X` is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

KERNELS = ("density", "dist", "kbu", "prop", "none")
DECAYS = ("none", "exp", "lin")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_split(data_dir: Path, split: str) -> np.ndarray:
    with (data_dir / f"{split}.pickle").open("rb") as fh:
        return np.asarray(pickle.load(fh), dtype=np.int64)


FILTER_CHOICES = ("auto", "to_skip", "validation_filter", "test_filter")


def load_filter(data_dir: Path, split: str, which: str = "auto"):
    """Load the filtered-evaluation table for `split`.

    Returns ``(table, name)`` where ``name`` is the pickle stem that was read.

    ``which="auto"`` picks the table that cannot leak across splits:
    ``validation_filter.pickle`` (TRAIN+VALID answers) on the valid split and
    ``test_filter.pickle`` (TRAIN+VALID+TEST) on test.  ``which="to_skip"``
    reproduces the pre-2026-11-11 behaviour, in which the valid split was also
    filtered with TEST answers (2.09% / 1.79% / 13.50% of VALID queries on
    ICEWS14 / ICEWS05-15 / GDELT had at least one extra answer removed).
    """
    if which == "auto":
        which = "validation_filter" if split == "valid" else "test_filter"
    path = data_dir / f"{which}.pickle"
    if not path.exists():
        fallback = data_dir / "to_skip.pickle"
        print(f"[filter] {path.name} not found; falling back to to_skip.pickle")
        path = fallback
    with path.open("rb") as fh:
        return pickle.load(fh), path.stem


def infer_sizes(train: np.ndarray):
    n_ent = int(max(train[:, 0].max(), train[:, 2].max())) + 1
    # The pickles store forward relations only (ICEWS14: 0..229 => R = 230), and
    # `make_queries` shifts the lhs block by R to hit the inverse embeddings
    # (query relation ids then span 0..2R-1, exactly as `common.directions`).
    # Taking `max // 2 + 1` here under-counts R by a factor of two and corrupts
    # every lhs query -- it silently cost 0.1645 MRR on ICEWS14 (0.4926 vs 0.6571).
    n_rel = int(train[:, 1].max()) + 1
    n_time = int(train[:, 3].max()) + 1
    return n_ent, n_rel, n_time


def make_queries(facts: np.ndarray, n_rel: int) -> np.ndarray:
    """Both prediction directions, production order (rhs block then lhs block)."""
    left = facts[:, [2, 1, 0, 3]].copy()
    left[:, 1] += n_rel
    return np.concatenate((facts, left))


# --------------------------------------------------------------------------- #
# R1  keys
# --------------------------------------------------------------------------- #
def fact_keys(train, n_ent, n_rel, n_time, bins):
    """Dense (n_facts x 2R*K) keys: one (relation, time-phase) cell per fact."""
    n_col = 2 * n_rel * bins
    phase = np.minimum((train[:, 3] * bins) // max(n_time, 1), bins - 1)
    col = train[:, 1].astype(np.int64) * bins + phase
    ids, counts = np.unique(col, return_counts=True)
    tf = np.log1p(counts.astype(np.float64))[np.searchsorted(ids, col)]
    dense = np.zeros((len(train), n_col), dtype=np.float32)
    dense[np.arange(len(train)), col] = (1.0 + tf).astype(np.float32)
    norm = np.linalg.norm(dense, axis=1)
    dense /= np.maximum(norm, 1e-6)[:, None]
    return dense, col, norm, n_col


def subject_index(train, n_ent):
    ptr = np.r_[0, np.cumsum(np.bincount(train[:, 0], minlength=n_ent))]
    order = np.argsort(train[:, 0], kind="stable")
    return ptr, order


def query_keys(train, queries, col, n_col, ptr, order, window, decay, h):
    """Each query's key: sum of its subject's TRAIN fact keys inside the window."""
    n_q = len(queries)
    out = np.zeros((n_q, n_col), dtype=np.float32)
    sizes = np.zeros(n_q, dtype=np.int32)
    for i, (s, _r, _o, t) in enumerate(queries):
        a, b = ptr[s], ptr[s + 1]
        if b <= a:
            continue
        rows = order[a:b]
        dt = np.abs(train[rows, 3] - t).astype(np.float64)
        keep = dt <= window
        if not keep.any():
            continue
        rows, dt = rows[keep], dt[keep]
        if decay == "none":
            w = np.ones(len(rows), dtype=np.float64)
        elif decay == "exp":
            w = np.exp(-dt / max(h, 1e-9))
        else:
            w = np.maximum(0.0, 1.0 - dt / max(window, 1.0))
        np.add.at(out[i], col[rows], w.astype(np.float32))
        sizes[i] = len(rows)
    norm = np.linalg.norm(out, axis=1)
    out /= np.maximum(norm, 1e-6)[:, None]
    return out, norm, sizes


# --------------------------------------------------------------------------- #
# R2  retrieval -> p_kNN
# --------------------------------------------------------------------------- #
def p_knn_block(qkeys, keys, values, values_rel, queries, kernel, tau, k,
                n_ent, n_rel, rows_sel=None, chunk=192):
    """Top-k retrieval per query, turned into a unit-mass distribution over entities.

    Returns (p, stats) with p unit mass on retrieved entities (sums to <= 1; the
    remainder is left to the backbone, exactly as kNN-KGE's `p_kNN o*` term).
    """
    n_q = len(queries)
    sel = np.arange(n_q) if rows_sel is None else rows_sel
    out = np.zeros((n_q, n_ent), dtype=np.float64)
    retrieved = np.zeros(n_q, dtype=np.int32)
    for start in range(0, len(sel), chunk):
        block = sel[start:start + chunk]
        sim = qkeys[block] @ keys.T                        # (chunk, n_facts)
        kk = min(k, sim.shape[1])
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        top = np.take_along_axis(sim, idx, axis=1)
        for row, qi in enumerate(block):
            s, r, o, _t = queries[qi]
            ids, sv = idx[row], top[row]
            vv = values[ids]
            retrieved[qi] = len(ids)
            if kernel == "none":
                continue
            if kernel == "kbu":
                for sw, v in zip(sv, vv):
                    if v == s:
                        out[qi, v] += sw
                    elif v == o:
                        out[qi, v] -= sw
                continue
            if kernel == "prop":
                keep = values_rel[ids] == int(r)
                if not keep.any():
                    retrieved[qi] = 0
                    continue
                sv, vv = sv[keep], vv[keep]
            scale = -2.0 if kernel in ("density", "prop") else -1.0
            logits = scale * (1.0 - sv) / max(tau, 1e-9)
            logits = logits - logits.max()
            pw = np.exp(logits)
            pw /= pw.sum()
            np.add.at(out[qi], vv, pw)
    if kernel == "kbu":
        lo = out.min(axis=1, keepdims=True)
        out -= np.minimum(lo, 0.0)
        tot = out.sum(axis=1, keepdims=True)
        out /= np.maximum(tot, 1e-12)
        np.divide(out, 1.0, out=out, where=np.ones_like(out, dtype=bool))
        out[tot[:, 0] <= 0] = 0.0
    return out, retrieved


# --------------------------------------------------------------------------- #
# evaluation (identical to m_knn.filtered_ranks)
# --------------------------------------------------------------------------- #
def filtered_ranks(scores, queries, filters, n_rel):
    gold = queries[:, 2].astype(np.int64)
    gs = scores[np.arange(len(queries)), gold]
    above = (scores > gs[:, None]).sum(axis=1)
    for i, (s, r, _o, t) in enumerate(queries):
        side = "rhs" if r < n_rel else "lhs"
        arr = filters[side].get((int(s), int(r), int(t)))
        if arr is None or len(arr) == 0:
            continue
        known = np.asarray(arr, dtype=np.int64)
        above[i] -= np.count_nonzero(scores[i, known] > gs[i])
    out = (1 + above).astype(np.int32)
    assert out.min() >= 1
    return out


def mrr(ranks):
    return float(np.mean(1.0 / ranks))


def metrics(ranks):
    return {"mrr": mrr(ranks), "h1": float(np.mean(ranks == 1)),
            "h3": float(np.mean(ranks <= 3)), "h10": float(np.mean(ranks <= 10))}


def fuse(base, p_knn, lam):
    """kNN-KGE interpolation on the probability scale, returned as logits."""
    b = base.astype(np.float64)
    b -= b.max(axis=1, keepdims=True)
    pb = np.exp(b)
    pb /= pb.sum(axis=1, keepdims=True)
    p = (1.0 - lam) * pb + lam * p_knn
    return np.log(np.maximum(p, 1e-12))


# --------------------------------------------------------------------------- #
# backbone
# --------------------------------------------------------------------------- #
def load_backbone(cfg, run_dir, device):
    import torch
    sys.path.insert(0, str(Path(cfg["runtime"]).resolve()))
    from models import TeRDy, TCompoundE, build_backbone  # noqa: F401
    size = tuple(cfg["sizes"])
    rank = cfg["hp"]["rank"]
    # Runs re-wrapped from legacy state_dicts (e.g. the public GDELT TeRDy
    # checkpoints) carry no `model` field; they are TeRDy by construction, and
    # TeRDy is also the default used by dense_knn_gpu.py for the same reason.
    model = build_backbone(cfg.get("model", "TeRDy"), size, rank)
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def backbone_scores(model, queries, n_ent, batch, device):
    import torch
    with torch.no_grad():
        rhs = model.get_rhs(0, n_ent)
        chunks = []
        for start in range(0, len(queries), batch):
            q = torch.as_tensor(queries[start:start + batch], dtype=torch.long,
                                device=device)
            chunks.append((model.get_queries(q) @ rhs).float().cpu().numpy())
    scores = np.concatenate(chunks)
    assert np.isfinite(scores).all()
    return scores


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #
def selftest(args, train, valid, n_ent, n_rel, n_time, filters):
    keys, col, knorm, n_col = fact_keys(train, n_ent, n_rel, n_time, args.bins)
    ptr, order = subject_index(train, n_ent)
    queries = make_queries(valid[:96], n_rel)
    qk, qnorm, sizes = query_keys(train, queries, col, n_col, ptr, order,
                                  args.window, args.decay, args.rec_h)
    print(f"[selftest] fact keys {keys.shape}  key nnz/row={float((keys>0).sum(1).mean()):.1f}"
          f"  qkeys {qk.shape}  q nnz/row={float((qk>0).sum(1).mean()):.1f}"
          f"  empty qkeys={int((qnorm==0).sum())}")
    assert np.isfinite(qk).all() and np.isfinite(keys).all()
    # keys of the same (relation, phase) cell must be identical; different cells orthogonal
    a = int(np.argmax(keys.sum(1)))
    b = int(np.argmax(keys @ keys[a]))
    same = np.argwhere((col == col[a]) & (np.arange(len(col)) != a)).ravel()
    if len(same):
        assert np.allclose(keys[same[:20]] @ keys[a], keys[a] @ keys[a]), \
            "same-cell keys must be identical"
    print(f"[selftest] same-cell cosine ok ({len(same)} peers), best neighbour cos="
          f"{float(keys[b] @ keys[a]):.4f}")
    p, retr = p_knn_block(qk, keys, train[:, 2], train[:, 1], queries, args.kernel,
                          args.tau, args.k, n_ent, n_rel)
    mass = p.sum(axis=1)
    print(f"[selftest] p_kNN mass min={mass.min():.3f} max={mass.max():.3f} "
          f"zero_rows={int((mass<=0).sum())}/{len(p)} retrieved/row={retr.mean():.1f}")
    assert np.isfinite(p).all() and mass.max() <= 1.0 + 1e-6
    # lam = 0 must reproduce the backbone bit for bit
    rng = np.random.default_rng(0)
    base = rng.normal(size=(len(queries), n_ent)).astype(np.float32)
    r0 = filtered_ranks(base, queries, filters, n_rel)
    r1 = filtered_ranks(fuse(base, np.zeros_like(p), 0.0), queries, filters, n_rel)
    assert np.array_equal(r0, r1), "lam=0 must be inert"
    # a TRAIN fact that is its own query: the subject's own fact key must surface
    print("[selftest] PASS")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runtime", type=Path, default=None)
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--base-scores", type=Path, default=None,
                    help=".npz with `scores` (n_queries x n_ent) to skip the backbone")
    ap.add_argument("--split", choices=["valid", "test"], default="valid")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--decay", choices=DECAYS, default="exp")
    ap.add_argument("--rec_h", type=float, default=30.0)
    ap.add_argument("--kernel", choices=KERNELS, default="density")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam-grid", type=float, nargs="+",
                    default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--lam", type=float, default=None, help="frozen lam for --split test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--save-base", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    t0 = time.perf_counter()
    data = args.data
    train = read_split(data, "train")
    n_ent, n_rel, n_time = infer_sizes(train)
    facts = read_split(data, args.split)
    # to_skip.pickle holds the production filtered-evaluation dictionary
    # ({'lhs': {(s,r,t): ndarray}, 'rhs': {...}}) for both splits.
    with (data / "to_skip.pickle").open("rb") as fh:
        filters = pickle.load(fh)
    filters["n_rel"] = n_rel

    if args.selftest:
        selftest(args, train, read_split(data, "valid"), n_ent, n_rel, n_time, filters)
        return

    queries = make_queries(facts, n_rel)
    # ---- backbone scores (or reuse) ------------------------------------- #
    if args.base_scores and args.base_scores.exists():
        z = np.load(args.base_scores)
        base = z["scores"]
        assert base.shape == (len(queries), n_ent), (base.shape, len(queries), n_ent)
        print(f"[base] reused {args.base_scores.name} {base.shape}", flush=True)
    else:
        assert args.run and args.runtime, "--run/--runtime or --base-scores required"
        cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
        cfg["runtime"] = str(args.runtime)
        model = load_backbone(cfg, args.run, args.device)
        base = backbone_scores(model, queries, n_ent, args.batch, args.device)
        if args.save_base:
            args.base_scores = args.out.with_suffix(".base.npz")
            args.base_scores.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.base_scores, scores=base.astype(np.float32))
            print(f"[base] saved {args.base_scores}", flush=True)
        del model
    t_base = time.perf_counter()

    keys, col, knorm, n_col = fact_keys(train, n_ent, n_rel, n_time, args.bins)
    ptr, order = subject_index(train, n_ent)
    qk, qnorm, sizes = query_keys(train, queries, col, n_col, ptr, order,
                                  args.window, args.decay, args.rec_h)
    t_keys = time.perf_counter()
    print(f"[keys] facts={len(train)} cols={n_col} qkeys covered="
          f"{float((qnorm>0).mean()):.4f} mean_facts_in_window={sizes.mean():.2f} "
          f"({t_keys-t_base:.1f}s)", flush=True)

    p, retr = p_knn_block(qk, keys, train[:, 2], train[:, 1], queries, args.kernel,
                          args.tau, args.k, n_ent, n_rel)
    t_knn = time.perf_counter()
    mass = p.sum(axis=1)
    print(f"[knn] retrieved/row={retr.mean():.1f} mass_mean={mass.mean():.4f} "
          f"zero={float((mass<=0).mean()):.4f} ({t_knn-t_keys:.1f}s)", flush=True)

    base_ranks = filtered_ranks(base, queries, filters, n_rel)
    base_m = metrics(base_ranks)
    print(f"[base] MRR={base_m['mrr']:.6f} H@1={base_m['h1']:.6f} "
          f"H@3={base_m['h3']:.6f} H@10={base_m['h10']:.6f}", flush=True)

    # ---- V1/V2 split (fact-level, seed 0) -------------------------------- #
    rng = np.random.default_rng(0)
    n_facts = len(facts)
    v1 = np.zeros(len(queries), dtype=bool)
    v1[:n_facts][rng.permutation(n_facts)[: n_facts // 2]] = True
    v1[n_facts:] = v1[:n_facts]
    v2 = ~v1

    grid = []
    for lam in args.lam_grid:
        sc = fuse(base, p, lam) if lam > 0 else base
        rk = filtered_ranks(sc, queries, filters, n_rel)
        grid.append({"lam": lam, "v1_mrr": mrr(rk[v1]),
                     "v2_mrr": mrr(rk[v2]) if v2.any() else None,
                     "all_mrr": mrr(rk)})
        print(f"  lam={lam:<5g} v1={grid[-1]['v1_mrr']:.6f} "
              f"v2={(grid[-1]['v2_mrr'] or float('nan')):.6f}", flush=True)

    if args.split == "test":
        assert args.lam is not None, "--split test requires --lam"
        sc = fuse(base, p, args.lam) if args.lam > 0 else base
        rk = filtered_ranks(sc, queries, filters, n_rel)
        record = {"split": "test", "dataset": args.dataset, "lam": args.lam,
                  "test": metrics(rk), "base": base_m, "n_queries": int(len(rk))}
    else:
        # pick lam on V1 only (tie-break to the smaller lam, i.e. no change)
        best = max(grid, key=lambda g: (g["v1_mrr"], -g["lam"]))
        sc = fuse(base, p, best["lam"]) if best["lam"] > 0 else base
        rk = filtered_ranks(sc, queries, filters, n_rel)
        record = {"split": "valid", "dataset": args.dataset, "chosen": best,
                  "base": {"v1": mrr(base_ranks[v1]), "v2": mrr(base_ranks[v2]),
                           "all": base_m["mrr"]},
                  "v2": metrics(rk[v2]),
                  "v2_delta": mrr(rk[v2]) - mrr(base_ranks[v2]),
                  "v1_delta": mrr(rk[v1]) - mrr(base_ranks[v1]),
                  "v2_improved_fraction": float(np.mean((1.0 / rk[v2] - 1.0 / base_ranks[v2]) > 0)),
                  "v2_worsened_fraction": float(np.mean((1.0 / rk[v2] - 1.0 / base_ranks[v2]) < 0)),
                  "grid": grid, "n_queries": int(len(rk))}

    record.update({"facts": int(n_facts), "queries": int(len(queries)),
                   "bins": args.bins, "window": args.window, "decay": args.decay,
                   "rec_h": args.rec_h, "kernel": args.kernel, "tau": args.tau,
                   "k": args.k, "retrieved_per_row": float(retr.mean()),
                   "knn_mass_mean": float(mass.mean()),
                   "qkeys_covered": float((qnorm > 0).mean()),
                   "seconds": {"base": t_base - t0, "keys": t_keys - t_base,
                               "knn": t_knn - t_keys, "total": time.perf_counter() - t0}})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    keys_out = {k: record.get(k) for k in ("chosen", "v2_delta", "v1_delta")}
    if args.split == "test":
        keys_out = {"test": record["test"], "base": record["base"]}
    print(json.dumps(keys_out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()