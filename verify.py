"""Verify Tables 1–4 against the released facts and ranks. Add --appendix for A1–A7."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tools.facts import DATASETS, SPLITS, clean_and_audit, dimensions, load_facts, seen_directions

ROOT = Path(__file__).resolve().parent
ARMS = {"base": "Backbone", "cp": "+CP", "dr": "+DR", "both": "DSR", "pure": "Retrieval only"}
METRICS = ("MRR", "H@1", "H@3", "H@10")


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_files():
    for path, expected in load_json("sha256.json").items():
        with (ROOT / path).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


class Audit:
    def __init__(self):
        rows = read_csv(ROOT / "paper-values.csv")
        self.expected = {(r["table"], r["dataset"], r["backbone"], r["metric"]): r["paper"] for r in rows}
        self.records = []
        self.checked = set()

    def add(self, table, ds, bb, numbers, sources):
        for name, number in numbers.items():
            key = (table, ds, bb, name)
            if key in self.checked:
                raise ValueError(f"Duplicate comparison: {key}")
            self.checked.add(key)
            paper = self.expected[key]
            digits = len(paper.partition(".")[2])
            # Hyperparameters are exact. For measured statistics compare at print precision.
            exact = table == "A1" or (table == "A6" and name in ("K", "tau", "DR weight", "CP weight"))
            match = (float(number) == float(paper) if exact
                     else float(f"{number:.{digits}f}") == float(paper))
            self.records.append(dict(table=table, dataset=ds, backbone=bb, metric=name, paper=paper,
                                     computed=float(number), status="match" if match else "difference",
                                     sources="|".join(sources)))

    def finish(self, appendix):
        required = {key for key in self.expected if appendix or not key[0].startswith("A")}
        if self.checked != required:
            raise ValueError(f"Coverage differs from the reference: {sorted(required ^ self.checked)}")
        tables = sorted({key[0] for key in required})
        for t in tables:
            counts = Counter(r["status"] for r in self.records if r["table"] == t)
            print(f"Table {t:>2}    {counts['match']:3} match    {counts['difference']:2} differ")
        for r in self.records:
            if r["status"] == "difference":
                print(f"{r['table']}  {r['dataset']} / {r['backbone']}  {r['metric']}: "
                      f"paper {r['paper']}, computed {r['computed']:.8f}")
        return any(r["status"] == "difference" for r in self.records)


def audit_splits(audit, facts):
    for ds, splits in facts.items():
        entities, relations, timestamps = dimensions(splits)
        numbers = dict(Entities=entities, Relations=relations, Timestamps=timestamps)
        numbers.update({k.capitalize(): len(a) for k, a in splits.items()})
        audit.add("1", ds, "", numbers, [f"facts/{ds}.npz"])
    for ds in ("ICEWS14", "ICEWS05-15", "GDELT_PUB"):
        clean, overlap = clean_and_audit(facts[ds])
        reference = facts["GDELT_DCLEAN"] if ds == "GDELT_PUB" else facts[ds]
        if any(not np.array_equal(clean[k], reference[k]) for k in SPLITS):
            raise ValueError(f"{ds}: regenerated D-clean differs from archive")
        if ds == "GDELT_PUB":
            if overlap != 86737:
                raise ValueError(f"GDELT public TRAIN/TEST overlap: {overlap}")
            n = len(facts[ds]["test"])
            print(f"Exact GDELT public overlap: {overlap:,}/{n:,} = {100*overlap/n:.2f}%")


def evaluate_run(record, test, n_entities):
    path = record["ranks"]
    valid_path = record["run"].replace("_test.json", "_valid.json")
    valid = load_json(valid_path)
    test_log = load_json(record["run"])
    metrics, arrays = {}, {}
    with np.load(ROOT / path, allow_pickle=False) as z:
        n = len(test)
        if int(z["n_facts"]) != n or int(z["q_stride"]) != 1:
            raise ValueError(f"Subsample in full-test audit: {path}")
        fid, direction, target = (z[k] for k in ("fact_id", "direction", "target"))
        if not np.all((direction == 0) | (direction == 1)) or not np.array_equal(
                np.sort(2*fid + direction), np.arange(2*n)):
            raise ValueError(f"Missing or duplicated query identities in {path}")
        if not np.array_equal(target, test[fid, np.where(direction == 0, 2, 0)]):
            raise ValueError(f"Gold targets disagree with quadruples in {path}")
        if str(z["checkpoint_id"]).replace("\\","/") != test_log["run"].replace("\\","/"):
            raise ValueError(f"Checkpoint mismatch in {path}")
        columns = {"base": "base"}
        for key in z.files:
            if key.startswith("rank::"):
                arm, *encoded = key[6:].split("|")
                selected = valid["picks"][arm]
                expected = [selected[k] for k in ("k", "tau", "g1", "g2")]
                if arm in columns or list(map(float, encoded)) != expected:
                    raise ValueError(f"{path}: TEST configuration differs from VALID-1 for {arm}")
                columns[arm] = key
        if set(columns) != set(ARMS):
            raise ValueError(f"Missing arm in {path}")
        order = np.argsort(direction.astype(np.int64)*n + fid)
        for arm, col in columns.items():
            ranks = z[col]
            if ranks.shape != (2*n,) or ranks.dtype.kind not in "iu" or ranks.min()<1 or ranks.max()>n_entities:
                raise ValueError(f"Invalid filtered ranks in {path}:{col}")
            arrays[arm] = ranks[order]
            metrics[arm] = [float(np.mean(1.0/ranks)), *[float(np.mean(ranks<=k)) for k in (1,3,10)]]
    return metrics, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--appendix", action="store_true", help="Also recompute diagnostic tables and fact-level intervals")
    ap.add_argument("--output", type=Path, help="Write the cell-by-cell audit and per-seed metrics to this directory")
    args = ap.parse_args()
    verify_files()
    audit = Audit()
    facts = load_facts(ROOT)
    audit_splits(audit, facts)
    records = load_json("runs.json")
    if len(records) != 24:
        raise ValueError("Expected 24 runs")
    seed_rows = []
    wins = 0
    for ds in DATASETS:
        splits = facts[ds]
        n = 2 * len(splits["test"])
        n_entities = dimensions(splits)[0]
        seen = seen_directions(splits).reshape(-1) if args.appendix and ds != "GDELT_PUB" else None
        for bb in ("TeRDy", "TCompoundE"):
            runs = [r for r in records if (r["dataset"], r["backbone"]) == (ds, bb)]
            if [r["seed"] for r in runs] != [0, 1, 2]:
                raise ValueError(f"{ds}/{bb}: expected seeds 0, 1 and 2")
            metrics, ranks = [], []
            for run in runs:
                run_metrics, run_ranks = evaluate_run(run, splits["test"], n_entities)
                metrics.append(run_metrics)
                ranks.append(run_ranks)
                if ds != "GDELT_PUB" and run_metrics["both"][0] > max(run_metrics[a][0] for a in ("cp","dr","pure")):
                    wins += 1
                for arm, label in ARMS.items():
                    seed_rows.append(dict(dataset=ds, backbone=bb, seed=run["seed"], arm=label, queries=n,
                                          **dict(zip(METRICS, run_metrics[arm], strict=True)), source=run["ranks"]))
            means = {a: np.mean([m[a] for m in metrics], axis=0) for a in ARMS}
            sources = [r["ranks"] for r in runs]
            audit.add("3", ds, bb, {"Queries": n, **{label: means[a][0] for a,label in ARMS.items()}}, sources)
            if bb == "TeRDy" and ds != "GDELT_DCLEAN":
                audit.add("2", ds, bb, dict(zip(METRICS, means["both"], strict=True)), sources)
            if ds != "GDELT_PUB":
                audit.add("4", ds, bb, {ARMS[a]+" "+m: value for a in ("base","both")
                                        for m,value in zip(METRICS,means[a],strict=True)}, sources)
                if args.appendix:
                    from tools.appendix import audit_setting
                    audit_setting(audit, ROOT, ds, bb, runs, metrics, ranks, seen)
    print(f"DSR above every single-source arm on fact-disjoint TEST: {wins}/18")
    if wins != 18:
        raise ValueError("Abstract count differs from the archive")
    different = audit.finish(args.appendix)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "audit.csv", audit.records)
        write_csv(args.output / "per-seed.csv", seed_rows)
    return int(different)


if __name__ == "__main__":
    raise SystemExit(main())
