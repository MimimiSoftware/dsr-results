#!/usr/bin/env python3
"""Cache per-direction (base scores, prior scores, target, filter) for one
(backbone, dataset, seed, split).  Everything downstream (gate feature
engineering / objective search) then runs in seconds instead of re-running the
7-minute prior computation.

Replicates gate_clean.py's pass_split() EXACTLY (same batch loop, same order:
rhs block then lhs block, same prior kernel, same unfiltered score rows).
The published runtime is imported read-only via --repo.
"""
from __future__ import annotations
import argparse, os, pickle, sys, time
from pathlib import Path

import numpy as np
import torch


def load_pickle(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def build_history(train):
    s = train[:, 0].astype(np.int64); r = train[:, 1].astype(np.int64)
    o = train[:, 2].astype(np.int64); t = train[:, 3].astype(np.int64)
    so = np.argsort(s, kind="stable"); oo = np.argsort(o, kind="stable")
    return ((s[so], t[so], r[so], o[so]), (o[oo], t[oo], r[oo], s[oo]))


def raw_prior(known, relf, tq, hist, n_base, n_ent, tau, beta, tau2=None, w1=1.0):
    B = len(known)
    out = np.zeros((B, n_ent), dtype=np.float32)
    inv = relf >= n_base
    for i in range(B):
        key, T, R, Oth = hist[1] if inv[i] else hist[0]
        lo = np.searchsorted(key, known[i], "left")
        hi = np.searchsorted(key, known[i], "right")
        if hi <= lo:
            continue
        dt = np.abs(tq[i] - T[lo:hi]).astype(np.float32)
        w = np.exp(-dt / max(tau, 1e-6)).astype(np.float32)
        if tau2 is not None:
            w = (w1 * w + (1.0 - w1) * np.exp(-dt / max(tau2, 1e-6))).astype(np.float32)
        if beta:
            brel = relf[i] - n_base if inv[i] else relf[i]
            w = w * (1.0 + beta * (R[lo:hi] == brel))
        out[i] = np.bincount(Oth[lo:hi], weights=w, minlength=n_ent)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--backbone", required=True, choices=['TeRDy', 'TCompoundE', 'TNTComplEx'])
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=30.0)
    ap.add_argument("--tau2", type=float, default=0.0)
    ap.add_argument("--w1", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=64.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--valid_cap", type=int, default=60000)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.repo))
    device = torch.device(args.device)
    dd = os.path.join(args.data, args.dataset)
    train = load_pickle(os.path.join(dd, "train.pickle"))
    maxis = np.max(train, axis=0)
    n_ent = int(max(maxis[0], maxis[2]) + 1)
    n_pred = int(maxis[1] + 1) * 2
    n_base = n_pred // 2

    if args.split == "valid":
        split = load_pickle(os.path.join(dd, "valid.pickle"))
        skip = load_pickle(os.path.join(dd, "validation_filter.pickle"))
        rng = np.random.default_rng(0)
        if args.valid_cap and 2 * len(split) > args.valid_cap:
            n_v = args.valid_cap // 2
            split = split[np.sort(rng.choice(len(split), n_v, replace=False))]
    else:
        split = load_pickle(os.path.join(dd, "test.pickle"))
        skip = load_pickle(os.path.join(dd, "test_filter.pickle"))

    from models import TeRDy, TCompoundE, build_backbone
    # n_ts must match gate_clean.py exactly (max over train/valid/test) or the
    # checkpoint will not load; load the other split's timestamps if needed.
    _v = load_pickle(os.path.join(dd, "valid.pickle"))
    _t = load_pickle(os.path.join(dd, "test.pickle"))
    n_ts = int(max(maxis[3], _v[:, 3].max(), _t[:, 3].max()) + 1)
    del _v, _t
    model = build_backbone(args.backbone, (n_ent, n_pred, n_ent, n_ts), args.rank)
    model = model.to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()
    rhs_all = model.get_rhs(0, n_ent)
    hist = build_history(train)

    t0 = time.time()
    ex = torch.from_numpy(split.astype("int64")).to(device)
    BASE, PRI, TG = [], [], []
    FL = []
    with torch.no_grad():
        for m in ("rhs", "lhs"):
            q = ex.clone()
            if m == "lhs":
                q = q[:, [2, 1, 0, 3]]
                q[:, 1] = q[:, 1] + n_base
            N = len(q)
            for b0 in range(0, N, args.batch):
                qb = q[b0:b0 + args.batch]
                base = (model.get_queries(qb) @ rhs_all).float().cpu().numpy()
                kn = qb[:, 0].cpu().numpy(); rf = qb[:, 1].cpu().numpy()
                tq = qb[:, 3].cpu().numpy()
                pr = raw_prior(kn, rf, tq, hist, n_base, n_ent, args.tau, args.beta,
                               tau2=(args.tau2 or None), w1=args.w1)
                tg = qb[:, 2].cpu().numpy()
                keys = list(zip(qb[:, 0].cpu().tolist(), qb[:, 1].cpu().tolist(),
                                qb[:, 3].cpu().tolist()))
                for i in range(len(qb)):
                    BASE.append(base[i].astype(np.float32))
                    PRI.append(pr[i].astype(np.float32))
                    TG.append(int(tg[i]))
                    FL.append(np.array([x for x in skip[m].get(keys[i], ())
                                        if 0 <= x < n_ent], dtype=np.int32))
                if b0 % (args.batch * 40) == 0:
                    print(f"  {m} {b0}/{N}  {time.time()-t0:.0f}s", flush=True)

    BASE = np.asarray(BASE, dtype=np.float32)
    PRI = np.asarray(PRI, dtype=np.float32)
    TG = np.asarray(TG, dtype=np.int32)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, BASE=BASE, PRI=PRI, TG=TG, FL=np.array(FL, dtype=object),
             n_ent=np.int64(n_ent), facts=split)
    print(f"{args.split}: {len(TG)} directions  n_ent={n_ent}  "
          f"-> {out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())