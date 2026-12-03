"""Appendix A1–A7. Sources and comparison precision are recorded per cell."""
import json
from pathlib import Path

import numpy as np

REGIMES = {"cp_default": "Time + relation", "cp_flat": "Frequency",
           "cp_flat_beta": "Frequency + relation", "cp_notime_bonus_off": "Time only"}
REFERENCE_ARM = {"ICEWS14": {"TeRDy": "dr", "TCompoundE": "dr"},
                 "ICEWS05-15": {"TeRDy": "dr", "TCompoundE": "cp"},
                 "GDELT_DCLEAN": {"TeRDy": "pure", "TCompoundE": "pure"}}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def paired_ci(treatment, reference):
    # The caller has explicitly sorted by (direction, fact_id). Preserve
    # forward/inverse pairing, including when a source file permutes its rows.
    paired = (1.0/treatment - 1.0/reference).reshape(2, -1).mean(axis=0)
    rng = np.random.default_rng(20261111)
    means = np.empty(5000, dtype=np.float64)
    for i in range(len(means)):
        means[i] = paired[rng.integers(0, len(paired), len(paired))].mean()
    return np.percentile(means, [2.5, 97.5])


def frequency_gains(local, ds, bb):
    short = ds.split("_")[0]
    deltas = {v: [] for v in REGIMES}
    bases, sources = [], []
    for seed in range(3):
        if bb == "TeRDy":
            suffix = f"_s{seed}" if seed else ""
            prefix = local / f"freqbase/{short}_TeRDy{suffix}"
        else:
            prefix = local / f"tce_paper/freq/{ds}_s{seed}"
        paths = [Path(f"{prefix}_{part}.json") for part in ("valid","test")]
        valid, test = map(read, paths)
        sources.extend(paths)
        bases.append(test["base"]["all"])
        for name in REGIMES:
            def grid(log):
                return next(v["grid"] for v in log["variants"] if v["name"] == name)
            weight = max(grid(valid), key=lambda c: c["v1"])["g1"]
            cell = next(c for c in grid(test) if c["g1"] == weight)
            deltas[name].append(cell["all"] - test["base"]["all"])
    numbers = {"Backbone": np.mean(bases)}
    for key, label in REGIMES.items():
        numbers[label+" gain"] = np.mean(deltas[key])
        numbers[label+" SD"] = np.std(deltas[key], ddof=1)
    return numbers, sources


def audit_setting(audit, root, ds, bb, runs, metrics, ranks, seen):
    local = root / "results/local"
    short = ds.split("_")[0]
    tce = bb == "TCompoundE"
    rank_paths = [root / r["ranks"] for r in runs]
    def add(number, values, paths):
        audit.add("A"+str(number), ds, bb, values, [p.relative_to(root).as_posix() for p in paths])

    valid_path = root / runs[0]["run"].replace("_test.json","_valid.json")
    cfg = read(valid_path)["picks"]
    cp, dr, both, pure = [cfg[a] for a in ("cp","dr","both","pure")]
    add(1, {"CP weight": cp["g1"], "DR K": dr["k"], "DR tau": dr["tau"], "DR weight": dr["g2"],
            "Joint K": both["k"], "Joint tau": both["tau"], "Joint CP": both["g1"], "Joint DR": both["g2"],
            "Pure K": pure["k"], "Pure tau": pure["tau"]}, [valid_path, rank_paths[0]])

    ref = REFERENCE_ARM[ds][bb]
    vs_single = [m["both"][0] - m[ref][0] for m in metrics]
    vs_base = [m["both"][0] - m["base"][0] for m in metrics]
    intervals = [paired_ci(r["both"], r[ref]) for r in ranks]
    add(2, {"Single gain": np.mean(vs_single), "Single SD": np.std(vs_single, ddof=1),
            "Base gain": np.mean(vs_base), "Base SD": np.std(vs_base, ddof=1),
            "Positive CIs": sum(lo > 0 for lo, _ in intervals), "Seeds": len(intervals),
            "Seed 0 lower": intervals[0][0], "Seed 0 upper": intervals[0][1]}, rank_paths)

    if tce:
        wide = local / f"tce_paper/tau3/{short}_TCompoundE_taucp30_test.json"
        narrow = local / f"tce_paper/tau3/{short}_TCompoundE_taucp3_test_v2.json"
    else:
        wide = local / f"clean/{short}_TeRDy_test.json"
        narrow = local / f"tau3/{short}_TeRDy_test.json"
    x = read(wide)["picks"]["both"]["all"]
    narrow_pick = read(narrow)["picks"]
    y = narrow_pick["both"]["all"]
    # When the joint arm selected zero CP, turning CP off gives exactly zero.
    # For GDELT, the archive reports the difference from the selected DR arm.
    marginal = 0.0 if narrow_pick["both"]["g1"] == 0 else y - narrow_pick["dr"]["all"]
    add(3, {"tau 30": x, "tau 3": y, "Difference": y-x, "CP marginal": marginal}, [wide, narrow])

    timing = (local / f"tce_paper/timing/{short}_TCompoundE_stream.json" if tce
              else local / f"timing/{short}_TeRDy.json")
    t = read(timing)
    fields = {"Queries":"n_q", "K":"k", "tau":"tau", "Cache (s)":"build_s", "Forward (s)":"backbone_s",
              "Retrieval (s)":"retrieve_s", "CP (s)":"cp_s", "Fusion (s)":"fuse_eval_s",
              "Total (s)":"total_s", "GPU peak (MiB)":"peak_gpu_MiB"}
    add(4, {label:t[key] for label,key in fields.items()}, [timing])

    deltas = [1/r["both"] - 1/r["base"] for r in ranks]
    seen_gain = [d[seen].mean() for d in deltas]
    unseen_gain = [d[~seen].mean() for d in deltas]
    shares = [100*d[~seen].sum()/d.sum() for d in deltas]
    add(5, {"Seen queries": seen.sum(), "Seen gain": np.mean(seen_gain), "Seen SD": np.std(seen_gain,ddof=1),
            "Unseen queries": (~seen).sum(), "Unseen gain": np.mean(unseen_gain),
            "Unseen SD": np.std(unseen_gain,ddof=1), "Unseen share (%)": np.mean(shares)},
        [root / f"facts/{ds}.npz", *rank_paths])

    if tce:
        v = local / "tce_paper/iso_valid_summary.json"
        off = local / f"tce_paper/iso_{ds}_s0.json"
        meta = read(v)[ds][0]
        settings = [meta[k] for k in ("k","tau","g2","g1")]
        controls = [meta["jv1"]-meta["ov1"], meta["jv2"]-meta["ov2"],
                    metrics[0]["both"][0]-read(off)["picks"]["both"]["all"]]
        sources = [v, off, rank_paths[0]]
    else:
        v = local / "review/isolation.json"
        row = next(r for r in read(v)["rows"] if r["dataset"] == short and r["backbone"] == bb)
        meta = row["valid"]
        settings = [meta[k] for k in ("k","tau","g_dr","g_cp")]
        controls = [meta["mrr_v1"]-meta["cp_off_v1"], meta["mrr_v2"]-meta["cp_off_v2"]]
        sources = [v]
        if ds == "GDELT_DCLEAN":
            full = local / "clean_e2/GDELT_dclean_TeRDy_locked2.json"
            log = read(full)
            controls.append(log["picked"]["all"] - log["dr_only_best"]["all"])
            sources.append(full)
        else:
            controls.append(row["test"]["both"]-row["test"]["cp_off"])
    add(6, dict(zip(("K","tau","DR weight","CP weight","VALID-1","VALID-2","TEST"),
                    settings+controls, strict=True)), sources)

    numbers, paths = frequency_gains(local, ds, bb)
    add(7, numbers, paths)
