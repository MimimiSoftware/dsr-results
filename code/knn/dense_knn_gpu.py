#!/usr/bin/env python3
"""GPU twin of `dense_knn_stream.py`: same key, same cosine top-k, same cache.

`dense_knn_stream.py` is all numpy/CPU (its `--device` flag is declared but never
used) and needs ~62 h for the full GDELT TEST split.  This file keeps the
algorithm *identical* and only moves the hot part to CUDA:

  * backbone + `get_queries` on the GPU (fp32, TF32 explicitly disabled);
  * query keys are computed on the GPU but **stored on the host** -- for GDELT
    TEST they are 683,922 x 6000 fp32 = 16.4 GB, so the whole matrix is never
    resident in VRAM.  Each (q-chunk x rank) block is copied to the GPU inside
    the store-chunk loop (see `--qkey-gpu-budget` for the opt-in alternative);
  * TRAIN facts are streamed in store chunks (`--store-chunk`), keys built on the
    GPU, and scored against every query block with `Q @ B.T` in fp32;
  * the running top-k lives on the GPU (n_q x k fp32: 1.4 GB for GDELT k=512)
    and is merged with `cat + torch.topk`, mirroring the CPU
    `concatenate + argpartition` merge;
  * the cache is written in exactly the CPU layout:
    `np.savez_compressed(cache, sim=..., val=...)`, unsorted, float32 / int32;
  * vote / fusion / lam grid / guard run in numpy exactly as in the CPU script,
    so the numbers are directly comparable rather than merely "close".

Usage (drop-in for the CPU script):

  python dense_knn_gpu.py --data ...\\ICEWS14 --runtime ...\\runtime \\
      --run knn_method\\runs_local\\plain101_ICEWS14 --split test --k 512 \\
      --tau 0.1 --stop_after_cache --cache work\\nb_gpu.npz --out work\\gpu.json

Numerical policy: fp32 throughout, no fp16/TF32.  L2 normalisation is
`x / max(||x||, 1e-8)` on the fp32 key matrix, same as the CPU version; the dot
products accumulate in fp32 on the tensor cores' fp32 path.
"""
from __future__ import annotations

import os

# Fragmentation guard for the score block + running top-k.  Only meaningful on
# Linux (Windows' WDDM allocator rejects it with a warning), so it is opt-in.
if os.environ.get("KNN_GPU_ALLOC_CONF"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                          os.environ["KNN_GPU_ALLOC_CONF"])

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


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _l2_rows(x, eps: float = 1e-8):
    """In-place row L2 normalisation, `x / max(||x||, eps)` (float32).

    In-place on purpose: a second copy of a 20,000 x 6,000 store block is 480 MB
    and the 8 GB card cannot afford it.  `x` is always a fresh tensor here
    (`get_queries` output), so the mutation is safe under `torch.no_grad()`.
    """
    n = x.norm(2, dim=1, keepdim=True).clamp_min(eps)
    return x.div_(n)


def _backbone_scores(model, queries, n_ent, dev, torch, chunk=1024):
    """`get_queries(q) @ get_rhs(0, n_ent)` in fp32, same block size as CPU."""
    n_q = len(queries)
    out = np.empty((n_q, n_ent), dtype=np.float32)
    rhs = model.get_rhs(0, n_ent)
    with torch.no_grad():
        for s in range(0, n_q, chunk):
            e = min(s + chunk, n_q)
            q = torch.as_tensor(queries[s:e], dtype=torch.long, device=dev)
            out[s:e] = (model.get_queries(q) @ rhs).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--store-chunk", type=int, default=20000,
                    help="TRAIN facts per streamed block")
    ap.add_argument("--q-chunk", type=int, default=512,
                    help="queries per score block")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", type=Path, default=None,
                    help="npz with the top-k indices/values/dists (reusable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump-p", type=Path, default=None)
    ap.add_argument("--q_stride", type=int, default=1,
                    help="pilot mode: keep every n-th fact of the split "
                         "(filters and guards still use the full split)")
    ap.add_argument("--stop_after_cache", action="store_true",
                    help="only write the neighbour cache and the base scores, "
                         "then exit (fusion is done chunked by score_from_nb.py)")
    ap.add_argument("--base_only", action="store_true",
                    help="skip the datastore scan entirely and only rewrite the "
                         "backbone score matrix (<out>.base.npz)")
    # ---- GPU-specific knobs (defaults reproduce the CPU behaviour) -------- #
    ap.add_argument("--key-chunk", type=int, default=4096,
                    help="facts per backbone forward when building keys")
    ap.add_argument("--qkey-gpu-budget", type=int, default=0, metavar="BYTES",
                    help="keep the query keys resident in VRAM when they fit in "
                         "this many bytes (0 = never, i.e. always stream by "
                         "query block; the CPU script never holds them on device "
                         "either). 683922x6000 fp32 needs 16.4 GB.")
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="torch.set_num_threads for the host-side pieces (0=leave)")
    ap.add_argument("--no-guard", action="store_true",
                    help="skip the official-filter VALID guard")
    ap.add_argument("--profile", action="store_true",
                    help="time each scan stage separately (adds a sync per "
                         "stage, so it distorts the throughput figure)")
    args = ap.parse_args()

    import torch
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False "
                         f"(torch {torch.__version__}, cuda {torch.version.cuda})")
    dev = torch.device(args.device)

    # TF32 would truncate the mantissa to 10 bits on the 5471370 x 6000 dot
    # products; the whole point of the comparison is that this is fp32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    sys.path.insert(0, str(args.runtime))
    from models import TCompoundE, TeRDy, build_backbone

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    # The architecture must follow config.json: a TCompoundE state_dict loads
    # into TeRDy without complaint (identical embedding key names) yet scores
    # through the FFT fusion path, which silently shifts every backbone score
    # (GDELT/TCompoundE seed0 stride 16: 0.212835 vs the correct 0.216765).
    _arch = cfg.get("model", "TeRDy")
    if _arch == "TCompoundE":
        model = TCompoundE(tuple(cfg["sizes"]), cfg["hp"]["rank"])
    elif _arch == "TeRDy":
        model = TeRDy(tuple(cfg["sizes"]), cfg["hp"]["rank"], alpha=10)
    else:
        model = build_backbone(_arch, tuple(cfg["sizes"]), cfg["hp"]["rank"])
    state = torch.load(args.run / "best.pt", map_location="cpu",
                       weights_only=True)
    model.load_state_dict(state)
    model.to(dev)
    model.eval()
    del state

    if dev.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"[gpu] {torch.cuda.get_device_name(dev)} arch={_arch} "
              f"torch={torch.__version__} cuda={torch.version.cuda} "
              f"free={free_b/2**30:.2f}/{total_b/2**30:.2f} GiB "
              f"tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, n_time = T.infer_sizes(train)
    filters, flt_name = T.load_filter(args.data, args.split, args.filter)
    qfacts = facts[:: args.q_stride] if args.q_stride > 1 else facts
    if args.q_stride > 1:
        print(f"[pilot] q_stride={args.q_stride}: "
              f"{len(qfacts)}/{len(facts)} {args.split} facts", flush=True)
    queries = T.make_queries(qfacts, n_rel)
    train_q = T.make_queries(train, n_rel)
    n_q, k = len(queries), args.k

    if args.base_only:
        t0 = time.perf_counter()
        with torch.no_grad():
            base = _backbone_scores(model, queries, n_ent, dev, torch)
        out_base = args.out.with_suffix(".base.npz")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_base, scores=base)
        rb = T.filtered_ranks(base, queries, filters, n_rel)
        print(f"[base-only] base MRR={T.mrr(rb):.6f} -> {out_base} "
              f"({time.perf_counter()-t0:.1f}s)", flush=True)
        return

    t0 = time.perf_counter()
    # ---- query keys: computed on GPU, kept on the host ------------------- #
    # host copy is 16.4 GB for the full GDELT TEST split; a second normalised
    # copy would double it for no reason, so normalise in place on device and
    # write straight into the host buffer.
    qkeys = np.empty((n_q, model.rank), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_q, args.key_chunk):
            e = min(s + args.key_chunk, n_q)
            f = torch.as_tensor(queries[s:e], dtype=torch.long, device=dev)
            kk = _l2_rows(model.get_queries(f)[:, :model.rank])
            qkeys[s:e] = kk.cpu().numpy()
    qn_cpu = qkeys                       # always available (used when streaming)
    qn_dev = None
    if args.qkey_gpu_budget and qkeys.nbytes <= args.qkey_gpu_budget:
        qn_dev = torch.from_numpy(qkeys).to(dev, non_blocking=False)
        print(f"[keys] queries {tuple(qkeys.shape)} "
              f"({qkeys.nbytes/2**30:.2f} GiB) resident on {dev}", flush=True)
    print(f"[keys] queries {qn_cpu.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ---- streaming top-k over the TRAIN datastore (on device) ------------ #
    best_sim = torch.full((n_q, k), float("-inf"), dtype=torch.float32,
                          device=dev)
    best_val = torch.zeros((n_q, k), dtype=torch.int32, device=dev)
    # score block + merge buffer are reused across iterations: allocating
    # (q_chunk, k + store_chunk) per call fragments VRAM on an 8 GB card.
    buf_sim = torch.empty((0, 0), dtype=torch.float32, device=dev)

    total = len(train_q)

    # Peak-residency guard.  Exceeding dedicated VRAM on Windows does not raise
    # OOM: the driver spills the tensor into shared host memory and the kernel
    # gets ~10x slower, which silently corrupts the throughput figure.  Measured
    # on an 8 GiB card at rank 6000: store-chunk 8000 -> 91k facts/s,
    # store-chunk 20000 -> 7k facts/s, both "successful".
    if dev.type == "cuda":
        # get_queries materialises 2*rank lhs/rel/time embeddings plus the FFT
        # complex buffers, so its peak is ~0.43 MiB per fact at rank 6000 --
        # measured identically on the ICEWS14 and GDELT checkpoints
        # (bench_keys.py: chunk 8000 -> 3847 MiB, 12000 -> 5590 MiB,
        #  16000 -> 7324 MiB, i.e. 0.4345 MiB/fact with a ~370 MiB base).
        #
        # Only buffers allocated *after* this point belong in the estimate:
        # best_sim / best_val / qn_dev already exist, and the caching allocator
        # is still holding the key-building blocks, which mem_get_info counts as
        # used.  Release them first or the free figure reads ~7 GiB too low.
        torch.cuda.empty_cache()
        per_fact = (int(0.4345 * 2**20)                     # get_queries peak
                    + model.rank * 4                        # bt
                    + args.q_chunk * 4                      # buf_sim (store side)
                    + args.q_chunk * 4)                     # sim
        est = per_fact * args.store_chunk + args.q_chunk * k * 4   # buf_sim (top-k side)
        free_b, total_b = torch.cuda.mem_get_info()
        headroom = free_b - est
        print(f"[vram] per store-chunk {est/2**30:.2f} GiB, free {free_b/2**30:.2f} "
              f"/ {total_b/2**30:.2f} GiB, headroom {headroom/2**30:+.2f} GiB",
              flush=True)
        if headroom < 0:
            max_sc = int((free_b * 0.9 - args.q_chunk * k * 4) / per_fact)
            print(f"[vram] WARNING: this tile does not fit; it will spill to "
                  f"shared memory and run ~10x slower. Lower --store-chunk "
                  f"(<={max_sc}) and/or --q-chunk.", flush=True)

    n_store_chunks = 0
    # phase timers (only meaningful with --profile, which syncs after each stage)
    t_key = t_mm = t_merge = t_h2d = 0.0

    def _sync():
        if args.profile and dev.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for c0 in range(0, total, args.store_chunk):
            c1 = min(c0 + args.store_chunk, total)
            m = c1 - c0
            _sync()
            pt = time.perf_counter()
            f = torch.as_tensor(train_q[c0:c1], dtype=torch.long, device=dev)
            bn = _l2_rows(model.get_queries(f)[:, :model.rank])
            bt = bn.t().contiguous()                     # (rank, m)
            del bn
            vals = torch.as_tensor(train_q[c0:c1, 2].astype(np.int32),
                                   dtype=torch.int32, device=dev)
            width = k + m
            if buf_sim.shape[0] < args.q_chunk or buf_sim.shape[1] != width:
                buf_sim = torch.empty((args.q_chunk, width), dtype=torch.float32,
                                      device=dev)
            _sync()
            t_key += time.perf_counter() - pt
            for s in range(0, n_q, args.q_chunk):
                e = min(s + args.q_chunk, n_q)
                pt = time.perf_counter()
                if qn_dev is not None:
                    q = qn_dev[s:e]
                else:
                    q = torch.as_tensor(qn_cpu[s:e], dtype=torch.float32,
                                        device=dev)
                _sync()
                t_h2d += time.perf_counter() - pt
                pt = time.perf_counter()
                sim = q @ bt                              # (q_chunk, m) fp32
                bs = buf_sim[: e - s]
                bs[:, :k] = best_sim[s:e]
                bs[:, k:] = sim
                del sim
                _sync()
                t_mm += time.perf_counter() - pt
                pt = time.perf_counter()
                # merge with the running top-k (CPU: concatenate + argpartition)
                topv, topi = torch.topk(bs, k, dim=1, largest=True, sorted=False)
                old = topi < k
                # gather from the *old* best_val before overwriting the slice;
                # the two clamps are separate no-ops (topi<k for the left branch,
                # topi-k<m for the right) and must not share a mutated tensor.
                new_val = torch.where(
                    old,
                    best_val[s:e].gather(1, topi.clamp(max=k - 1)),
                    vals[(topi - k).clamp(max=m - 1)],
                )
                best_sim[s:e] = topv
                best_val[s:e] = new_val
                _sync()
                t_merge += time.perf_counter() - pt
            n_store_chunks += 1
            if (c0 // args.store_chunk) % 5 == 0:
                el = time.perf_counter() - t0
                print(f"  [scan] {c1}/{total} facts ({el:.0f}s, "
                      f"{c1/el:.0f} store-facts/s)", flush=True)
    scan_sec = time.perf_counter() - t0
    work = float(n_q) * float(total)                  # (query, store-fact) pairs
    print(f"[scan] done in {scan_sec:.1f}s | {work/scan_sec/1e6:.1f} M pairs/s "
          f"| {total/scan_sec:.0f} store-facts/s (full query set per pass)",
          flush=True)
    if args.profile:
        # NB: with --profile the per-stage syncs serialise the pipeline, so
        # `scan_sec` above is the honest end-to-end number and these shares are
        # only indicative of where the time goes.
        tot = max(t_key + t_mm + t_merge + t_h2d, 1e-9)
        print(f"[profile] keys={t_key:.1f}s ({t_key/tot*100:.0f}%) "
              f"matmul={t_mm:.1f}s ({t_mm/tot*100:.0f}%) "
              f"merge={t_merge:.1f}s ({t_merge/tot*100:.0f}%) "
              f"h2d={t_h2d:.1f}s ({t_h2d/tot*100:.0f}%)", flush=True)
    del buf_sim
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- back to host, exactly the CPU arrays ---------------------------- #
    best_sim_np = best_sim.cpu().numpy()
    best_val_np = best_val.cpu().numpy()
    del best_sim, best_val
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, sim=best_sim_np, val=best_val_np)
        print(f"[cache] {args.cache} sim={best_sim_np.shape} "
              f"val={best_val_np.shape}", flush=True)

    if args.stop_after_cache:
        with torch.no_grad():
            base = _backbone_scores(model, queries, n_ent, dev, torch)
        out_base = args.out.with_suffix(".base.npz")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_base, scores=base)
        rb = T.filtered_ranks(base, queries, filters, n_rel)
        print(f"[stop] base MRR={T.mrr(rb):.6f} -> {out_base}", flush=True)
        return

    # ---- softmax(tau) vote: numpy, verbatim from the CPU script ---------- #
    p = np.zeros((n_q, n_ent), dtype=np.float32)
    for s in range(0, n_q, 2048):
        e = min(s + 2048, n_q)
        logits = best_sim_np[s:e] / args.tau
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        idx = best_val_np[s:e]
        np.add.at(p[s:e], (np.arange(e - s)[:, None].repeat(k, 1), idx), w)
    print(f"[vote] mass={p.sum(1).mean():.4f}", flush=True)
    if args.dump_p:
        np.savez_compressed(args.dump_p, p=p.astype(np.float16))

    with torch.no_grad():
        base = _backbone_scores(model, queries, n_ent, dev, torch)
    np.savez_compressed(args.out.with_suffix(".base.npz"), scores=base)

    rb = T.filtered_ranks(base, queries, filters, n_rel)
    re = T.filtered_ranks(p, queries, filters, n_rel)

    if args.split == "valid" and not args.no_guard:
        try:
            sys.path.insert(0, str(args.runtime))
            from common import filters as official_filters
            ref = json.loads((args.run / "best.json").read_text(encoding="utf-8"))
            rec_m = float(ref["metrics"]["mrr"])
            off = official_filters([train, facts], n_rel)
            got = T.mrr(T.filtered_ranks(base, queries, off, n_rel))
            print(f"[guard] official-filter VALID MRR={got:.6f} "
                  f"recorded={rec_m:.6f} diff={got-rec_m:+.6f}", flush=True)
            assert abs(got - rec_m) < 5e-3, (
                f"backbone does not reproduce best.json (got {got:.6f} vs "
                f"{rec_m:.6f}); n_rel={n_rel} is probably wrong")
        except (ImportError, FileNotFoundError):
            print("[guard] skipped (runtime common.py / best.json unavailable)",
                  flush=True)

    gold = queries[:, 2]
    top1 = base.argmax(1)
    wrong = top1 != gold
    rows = np.arange(n_q)
    print(f"[ev] base={T.mrr(rb):.4f} evidence={T.mrr(re):.4f} "
          f"| gold beats top1 (wrong) "
          f"{np.mean(p[rows, gold][wrong] > p[rows, top1][wrong]):.4f}", flush=True)

    rng = np.random.default_rng(0)
    # The CPU script uses nf = len(facts); with q_stride > 1 that indexes past
    # the end of a length-n_q array and raises IndexError.  len(queries) // 2 is
    # the same number whenever q_stride == 1 (n_q == 2 * len(facts)), so this is
    # bit-identical on every config the CPU script can actually finish, and it
    # additionally survives sub-sampled query sets.
    nf = n_q // 2
    v1 = np.zeros(n_q, dtype=bool)
    v1[rng.permutation(nf)[: nf // 2]] = True
    v1[nf:] = v1[:nf]
    grid = []
    for lam in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        rk = T.filtered_ranks(base if lam == 0 else T.fuse(base, p, lam),
                              queries, filters, n_rel)
        grid.append({"lam": lam, "v1": T.mrr(rk[v1]), "v2": T.mrr(rk[~v1]),
                     "all": T.mrr(rk)})
        print(f"  lam={lam:<5g} v1={grid[-1]['v1']:.6f} v2={grid[-1]['v2']:.6f} "
              f"all={grid[-1]['all']:.6f}", flush=True)
    best = max(grid, key=lambda g: (g["v1"], -g["lam"]))
    rec = {"dataset": str(args.data.name), "split": args.split, "tau": args.tau,
           "k": args.k, "base_mrr": T.mrr(rb), "ev_mrr": T.mrr(re),
           "chosen": best, "v1_delta": best["v1"] - T.mrr(rb[v1]),
           "v2_delta": best["v2"] - T.mrr(rb[~v1]), "grid": grid,
           "sec": time.perf_counter() - t0, "device": str(dev),
           "query_x_store": work, "pairs_per_sec": work / scan_sec,
           "store_facts_per_sec": total / scan_sec}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({k2: rec[k2] for k2 in ("dataset", "base_mrr", "ev_mrr",
                                            "chosen", "v1_delta", "v2_delta")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
