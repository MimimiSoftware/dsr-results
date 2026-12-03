# DSR research artifact

[Open the results website](https://mimimisoftware.github.io/dsr-results/) · [Manuscript audit](https://mimimisoftware.github.io/dsr-results/audit.html) · [Data and frozen weights](https://github.com/MimimiSoftware/dsr-results/releases)

DSR adds a copy prior and dense retrieval to frozen temporal knowledge graph embeddings. This repository accompanies *DSR: Dual-Source Residual Injection for Frozen Temporal Knowledge Graph Embeddings*. The source snapshot is identified by commit `513e33dc04b5ee65ab5172b6a28a601466f6b098`. The PDF used for the comparison has SHA-256 `b453275e3c6aaca7eb93eb387b93e5fb3cce6f0d83afbef47452932ab55fe289`.

## Verify the paper tables on CPU

Use Python 3.11 or newer and NumPy. The clone includes the 24 full-TEST rank files, their VALID-1 selection records, and the four preprocessed splits as integer arrays. GitHub credentials are optional.

```bash
git clone https://github.com/MimimiSoftware/dsr-results.git
cd dsr-results
python -m pip install numpy
python verify.py --output check-output
```

The checker validates file hashes, regenerates the GDELT D-clean splits in the original row order, binds each predicted rank to its gold test target, checks the locked evaluation configurations and recomputes MRR and Hits. It compares all 132 numerical fields in Tables 1–4 within the displayed precision, with Table 2 covering the DSR row. Published baselines are listed in [literature.csv](literature.csv).

Run `python verify.py --appendix --output check-output` to include A1–A7. This also runs 5,000 paired bootstrap replicates per seed and can take a few minutes. The command writes its CSV even when cells differ, and returns exit code 1 for any difference. Compare with [the published audit](tables/audit.csv) for expected discrepancies. A1 flags single-source choices and all joint settings agree. A2 compares the manuscript with a specified fact-pairing and bootstrap procedure. A5 flags three last-decimal differences for GDELT / TeRDy.

## Checkpoint replay

Use PyTorch with CUDA and NumPy for the documented GPU evaluation. The command downloads the selected input and checkpoint archives from public Releases, verifies their SHA-256 digests, rebuilds exact top-512 neighbours from TRAIN, then evaluates the frozen VALID-1 picks on full TEST. Outputs go under `work/`. The command accepts all four dataset identifiers, both backbones and seed IDs 0–2.

```bash
python tools/replay.py --dataset ICEWS14 --backbone TeRDy --seed 0
```

The tested example used an RTX 4060 Laptop GPU and PyTorch 2.7.1+cu118. DSR reached 0.6511044 MRR versus 0.6510765 in the archived run. The comparison is rounded to 0.6511 at four decimals, and 17,917 of 17,926 DSR query ranks agree exactly. The [replay comparison](replay/comparison.json) includes all five arms. Full GDELT retrieval and ICEWS05-15 runs require more memory and time. `--store-chunk`, `--query-chunk` and `--eval-chunk` control memory use.

- [checkpoints.json](checkpoints.json) maps every run to its archive and checksums. Individual weights and raw split bundles are downloadable through [Releases](https://github.com/MimimiSoftware/dsr-results/releases).
- [runs.json](runs.json) maps every setting and seed to its TEST log and rank file. The companion *_valid.json contains the VALID-1 search results.
- [tables/per-seed.csv](tables/per-seed.csv) lists metrics by split, backbone, seed and arm. [paper-values.csv](paper-values.csv) lists the reference values from the PDF.
- Dataset redistribution terms are recorded in [LICENSE](LICENSE). `python tools/export_facts.py ARCHIVE_DIR --output facts` regenerates the integer arrays from the original archives.

The site uses plain HTML, CSS and JavaScript. To regenerate it, run `python tools/build_site.py` with the complete audit in `tables/`. The generated pages can also be opened directly from the checkout.

