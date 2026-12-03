"""Download one archived run and replay its frozen VALID-1 configuration on full TEST."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RELEASES = "https://github.com/MimimiSoftware/dsr-results/releases/download"
DATA = {"ICEWS14": ("data_ICEWS14.tar.gz", "ICEWS14"),
        "ICEWS05-15": ("data_ICEWS05-15.tar.gz", "ICEWS05-15"),
        "GDELT_DCLEAN": ("data_GDELT_dclean.tar.gz", "GDELT"),
        "GDELT_PUB": ("data_GDELT_public.tar.gz", "GDELT_public")}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(cache, tag, name, expected):
    dest = cache / name
    if dest.is_file() and sha256(dest) == expected:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".partial")
    print(f"Downloading {name}", flush=True)
    with urllib.request.urlopen(f"{RELEASES}/{tag}/{name}", timeout=120) as response, tmp.open("wb") as f:
        shutil.copyfileobj(response, f, 1024*1024)
    if sha256(tmp) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    os.replace(tmp, dest)
    return dest


def unpack(archive, work, prefix, names):
    found = set()
    with tarfile.open(archive) as bundle:
        for member in bundle:
            path = PurePosixPath(member.name)
            if path.parent.as_posix() != prefix or path.name not in names or not member.isfile():
                continue
            dest = work / prefix / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, dest.open("wb") as f:
                shutil.copyfileobj(source, f, 1024*1024)
            found.add(path.name)
    if not {"best.pt", "config.json"}.issubset(found) and prefix.startswith("runs/"):
        raise ValueError(f"Missing checkpoint or configuration in {archive.name}")
    if prefix.startswith("data/") and not {"train.pickle", "valid.pickle", "test.pickle"}.issubset(found):
        raise ValueError(f"Missing split in {archive.name}")


def run(script, args, work):
    subprocess.run([sys.executable, "-u", str(ROOT / script), *map(str, args)], cwd=work, check=True)


def compare(reference, replay):
    with np.load(reference, allow_pickle=False) as old, np.load(replay, allow_pickle=False) as new:
        if set(old.files) != set(new.files) or not all(np.array_equal(old[k], new[k])
                for k in ("fact_id", "direction", "target")):
            raise ValueError("Replay used different queries or configurations")
        print("Arm         Archived MRR   Replay MRR     Identical ranks")
        for k in old.files:
            if k != "base" and not k.startswith("rank::"):
                continue
            arm = k.split("::")[-1].split("|")[0]
            a, b = old[k], new[k]
            print(f"{arm:10s}  {np.mean(1/a):.8f}     {np.mean(1/b):.8f}     {np.sum(a==b):,}/{len(a):,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=DATA, required=True)
    ap.add_argument("--backbone", choices=("TeRDy","TCompoundE"), required=True)
    ap.add_argument("--seed", type=int, choices=(0,1,2), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--store-chunk", type=int, default=10000)
    ap.add_argument("--query-chunk", type=int, default=512)
    ap.add_argument("--eval-chunk", type=int, default=2048)
    ap.add_argument("--work", type=Path, default=ROOT/"work")
    args = ap.parse_args()

    index = json.loads((ROOT/"runs.json").read_text(encoding="utf-8"))
    record = next(r for r in index if (r["dataset"],r["backbone"],r["seed"]) ==
                  (args.dataset,args.backbone,args.seed))
    log = json.loads((ROOT / record["run"]).read_text(encoding="utf-8"))
    checkpoint = log["run"]
    entry = json.loads((ROOT/"checkpoints.json").read_text(encoding="utf-8"))[checkpoint]
    name, folder = DATA[args.dataset]
    data = f"data/{folder}"
    hashes = {name: digest for digest, name in (line.split() for line in
              (ROOT/"input-sha256.txt").read_text(encoding="utf-8").splitlines())}
    work = args.work.resolve() / f"{args.dataset}-{args.backbone}-s{args.seed}"
    cache = args.work.resolve() / "archives"
    cache.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    unpack(download(cache,"inputs-v1",name,hashes[name]), work, data,
           {"train.pickle","valid.pickle","test.pickle","test_filter.pickle","validation_filter.pickle","to_skip.pickle"})
    unpack(download(cache,entry["tag"],entry["name"],entry["sha256"]), work, checkpoint, {"config.json","best.pt"})
    if sha256(work/checkpoint/"best.pt") != entry["checkpoint_sha256"]:
        raise ValueError("Unpacked checkpoint hash mismatch")
    if args.dataset == "GDELT_PUB":
        run("tools/build_public_filters.py", ["--data",data], work)
    runtime = ROOT/"code/backbone"
    shared = ["--data",data,"--runtime",runtime,"--run",checkpoint,"--split","test",
              "--filter","test_filter","--device",args.device,"--q_stride",1]
    run("code/knn/dense_knn_gpu.py", [*shared,"--k",512,"--store-chunk",args.store_chunk,
        "--q-chunk",args.query_chunk,"--stop_after_cache","--cache","neighbors.npz","--out","scan.json"], work)
    valid = ROOT / record["run"].replace("_test.json","_valid.json")
    protocol = log["protocol"]
    run("code/knn/clean_eval.py", [*shared,"--backbone",args.backbone,"--rank",log["rank"],
        "--nb","neighbors.npz","--picks",valid,"--cp_tau",protocol["cp_tau"],"--cp_beta",protocol["cp_beta"],
        "--cp_mode",protocol["cp_mode"],"--cp_norm",protocol["cp_norm"],"--chunk",args.eval_chunk,
        "--dump_ranks","--out","replay.json"], work)
    compare(ROOT / record["ranks"], work/"replay_ranks.npz")
    print(f"Replay files: {work}")


if __name__ == "__main__":
    main()
