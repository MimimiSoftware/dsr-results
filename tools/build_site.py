"""Render the two static pages from verified CSV outputs. No network or JS build tools."""
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
GH = "https://github.com/MimimiSoftware/dsr-results"
NAMES = {"ICEWS14":"ICEWS14","ICEWS05-15":"ICEWS05-15","GDELT_DCLEAN":"GDELT · D-clean","GDELT_PUB":"GDELT · public"}
TITLES = {
    "1":"Dataset and split statistics", "2":"DSR on the public benchmarks", "3":"Five-arm ablation",
    "4":"Filtered MRR and Hits", "A1":"Locked configurations, seed 0", "A2":"Paired gains and intervals",
    "A3":"CP kernel width", "A4":"Stage timings and peak GPU memory", "A5":"Seen and unseen queries",
    "A6":"Fixed-retrieval CP control", "A7":"Historical-frequency variants",
}
METHODS = {
    "1":"Count the integer quadruples before inverse augmentation. The checker regenerates all three deduplicated GDELT splits and compares their contents and row order.",
    "2":"Compute the three TeRDy + DSR rows from archived ranks and round to three decimals. The paper combines them into a single DSR row. Literature baselines are transcribed separately.",
    "3":"For each arm, average reciprocal ranks over both TEST directions within each seed, then average the three seeds. VALID-1 picks are checked against the configuration encoded in each rank dump.",
    "4":"Compute MRR and the fractions of ranks at most 1, 3 and 10. Each of the six settings uses the complete fact-disjoint TEST set.",
    "A1":"Compare the printed configuration with the actual seed-0 VALID-1 picks and the labels in the TEST rank file. The joint configuration agrees in every setting. Listed discrepancies concern independently selected single-source arms.",
    "A2":"The comparator follows the paper caption. Compute sample SD across three seeds. Join directions by fact ID, average each pair’s reciprocal-rank difference and bootstrap facts 5,000 times with NumPy seed 20261111. The PDF gives fact-level 95% intervals without specifying a bootstrap seed. The audit reports the endpoints under this explicit procedure.",
    "A3":"Read the selected joint TEST cells for kernel widths 30 and 3. For GDELT / TeRDy the reported marginal is numerically the difference from independently selected DR (DR weight 160 versus joint DR weight 3). A fixed-weight CP-off contrast needs a matched evaluation.",
    "A4":"Compare the recorded stage durations, query counts, retrieval parameters and GPU peak with the printed run. Timings refer to the original machine.",
    "A5":"The archived stratification assigns a fact to a group by its original forward (s, r, t) in TRAIN. Both directions inherit that label. Compute the unseen fraction of the total gain within each seed, then average the three fractions.",
    "A6":"Compare the locked joint evaluation with CP disabled at the same retrieval configuration. GDELT TEST uses 504,718 directions.",
    "A7":"Select each variant’s coefficient on VALID-1 and look up that coefficient on TEST. Summarize gains over three seeds with sample SD. GDELT uses the fixed stride-16 subsample.",
}
E = html.escape


def rows(file):
    with (ROOT / file).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def link(file, label):
    return f'<a href="{E(file, quote=True)}">{E(label)}</a>'


def page(title, body):
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)} · DSR</title><meta name="description" content="Public DSR results, per-query ranks, frozen checkpoints and a numerical comparison with the manuscript."><link rel="stylesheet" href="site.css"></head>
<body><header><nav aria-label="Main navigation"><a class="brand" href="index.html">DSR <span>Research artifact</span></a>
<a href="index.html#results">Results</a><a href="audit.html">Audit</a><a href="index.html#reproduce">Reproduce</a><a href="{GH}">GitHub ↗</a></nav></header>
<main>{body}</main><footer><span>DSR · Temporal knowledge graph completion</span><a href="{GH}/blob/main/README.md">Repository guide ↗</a></footer></body></html>'''


def reference_rows(records):
    result = []
    for ds in NAMES:
        for bb in ("TeRDy","TCompoundE"):
            subset = [r for r in records if r["dataset"]==ds and r["backbone"]==bb]
            arms = ["Backbone","+CP","+DR","DSR","Retrieval only"]
            values = [mean(float(r["MRR"]) for r in subset if r["arm"]==arm) for arm in arms]
            label = NAMES[ds]
            anchor = ds+"-"+bb
            numeric = "".join(f'<td class="{"em" if j==3 else ""}">{v:.4f}</td>' for j,v in enumerate(values))
            result.append(f'<tr><th scope="row">{label}</th><td class="left">{bb}</td>'
                          f'<td>{int(subset[0]["queries"]):,}</td>{numeric}<td><a href="#{anchor}">Files</a></td></tr>')
    return "".join(result)


def data_index(runs):
    checkpoints = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf8"))
    groups = defaultdict(list)
    for r in runs:
        groups[(r["dataset"],r["backbone"])].append(r)
    result = []
    for (ds,bb), group in groups.items():
        entries = []
        for r in group:
            log = json.loads((ROOT / r["run"]).read_text(encoding="utf8"))
            asset = checkpoints[log["run"]]
            checkpoint_url = f"{GH}/releases/download/{asset['tag']}/{asset['name']}"
            refs = [link(r["run"].replace("_test.json","_valid.json"), "VALID selection"),
                    link(r["run"], "TEST log"), link(r["ranks"], "Rank dump (NPZ)"),
                    link(checkpoint_url, "Frozen weights")]
            entries.append(f'<tr><th>Seed {r["seed"]}</th>'+ "".join(f"<td>{x}</td>" for x in refs)+"</tr>")
        result.append(f'<details class="record" id="{ds}-{bb}"><summary>{NAMES[ds]} / {bb}</summary>'
                      '<div class="tablewrap"><table class="evidence"><tbody>'+ "".join(entries)+'</tbody></table></div></details>')
    return "".join(result)


def make_home(audit, records, runs):
    main = [r for r in audit if not r["table"].startswith("A")]
    diff = [r for r in audit if r["status"]=="difference"]
    where = ", ".join(t for t in TITLES if any(r["table"]==t for r in diff))
    check = f'{len(main)} numerical fields in Tables 1–4 agree at the printed precision.'
    notice = (f'The appendix comparison flags {len(diff)} fields in {where}. The audit shows each paper value, its recomputed counterpart and the supporting files.'
              if diff else 'All audited appendix fields agree.')
    rep = json.loads((ROOT/"replay/comparison.json").read_text(encoding="utf8"))
    gpu = rep["arms"]["both"]
    body = f'''<div class="hero"><div><h1>Dual-Source Residual Injection for Frozen Temporal Knowledge Graph Embeddings</h1>
<p>DSR adds a historical copy prior and dense retrieval to a frozen temporal knowledge graph model. Explore the three-seed results and trace each score to its per-query ranks.</p>
<div class="linkrow"><a href="#results">Explore results ↓</a><a href="audit.html">Compare with the paper →</a></div></div>
<aside aria-label="Largest fact-disjoint gain"><div class="scope">GDELT D-clean · TCompoundE</div>
<div class="big">+0.1251</div><div class="small">Mean reciprocal rank gain on full TEST</div>
<div class="bar-row"><span>Backbone</span><span class="track"><i style="width:57.26%"></i></span><b>0.2863</b></div>
<div class="bar-row"><span>DSR</span><span class="track"><i class="dsr" style="width:82.28%"></i></span><b>0.4114</b></div>
<div class="small">504,718 query directions · three seeds · bar scale 0–0.5 MRR</div></aside></div>
<section id="results"><div class="section-head"><h2>Full-test results</h2>{link("tables/per-seed.csv","Download per-seed metrics (CSV) ↗")}</div>
<p class="intro">DSR exceeds CP alone, DR alone and retrieval only in all 18 fact-disjoint seed evaluations. The public GDELT split has 86,737 of 341,961 TEST facts in TRAIN (25.36%).</p>
<div class="toolbar"><label>Metric view<select id="view"><option value="arms">Five-arm MRR</option><option value="both">DSR · MRR and Hits</option><option value="base">Backbone · MRR and Hits</option></select></label>
<label>Aggregation<select id="seed"><option value="mean">Three-seed mean</option><option value="0">Seed 0</option><option value="1">Seed 1</option><option value="2">Seed 2</option></select></label>
<label>Dataset<select id="ds"><option value="all">All splits</option>'''+ "".join(f'<option value="{d}">{n}</option>' for d,n in NAMES.items())+f'''</select></label></div>
<div class="tablewrap"><table aria-label="Full TEST performance"><thead><tr id="labels"><th>Dataset</th><th class="left">Backbone</th><th>Queries</th><th>Backbone</th><th>+CP</th><th>+DR</th><th class="em">DSR</th><th>Retrieval only</th><th>Evidence</th></tr></thead><tbody id="mainrows">{reference_rows(records)}</tbody></table></div>
<p class="caption">CP is the copy prior. DR is dense retrieval. Each TEST fact contributes a forward and an inverse query. The paper reports the arithmetic mean across three separately trained seeds.</p></section>
<section><div class="section-head"><h2>Manuscript audit</h2><a href="audit.html">Open the full comparison →</a></div>
<p class="intro">{check} Table 2 covers the authors’ DSR row. The comparison methods in that table come from the cited literature.</p>
<p class="note">{notice}</p><div class="linkrow">{link("tables/audit.csv","All comparisons (CSV)")} {link("paper-values.csv","Transcribed paper values (CSV)")} {link("literature.csv","Literature baselines (CSV)")}</div></section>
<section id="reproduce"><h2>Reproduce the results</h2><div class="twocol"><div><h3>Verify the main tables on CPU</h3>
<p>Python 3.11+ and NumPy are sufficient. The repository includes the integer facts, VALID selections and TEST ranks for all 24 runs.</p>
<pre><code>git clone https://github.com/MimimiSoftware/dsr-results.git
cd dsr-results
python -m pip install numpy
python verify.py</code></pre></div><div><h3>Replay a frozen checkpoint</h3>
<p>On a fresh full-TEST replay of ICEWS14 / TeRDy seed 0, DSR reached <strong>{gpu["replay_mrr"]:.7f}</strong>. The archived run scored <strong>{gpu["archive_mrr"]:.7f}</strong>. The two runs assigned identical DSR ranks to {gpu["identical_ranks"]:,} of {rep["queries"]:,} queries.</p>
<div class="linkrow">{link(GH+"/blob/main/README.md#checkpoint-replay","Replay instructions")} {link("replay/comparison.json","Measured differences")} {link(GH+"/releases","Download inputs & weights")}</div></div></div></section>
<section id="files"><h2>Evidence by run</h2><p class="intro">Each rank file contains the fact ID, query direction, gold target and five filtered ranks for every TEST query.</p>
{data_index(runs)}</section>
<script type="application/json" id="metrics">{json.dumps(records,separators=(",",":"))}</script>
<script src="results.js" defer></script>'''
    return page("Results and reproduction",body)


def make_audit(audit):
    parts = []
    for t,name in TITLES.items():
        cells = [r for r in audit if r["table"]==t]
        diffs = sum(r["status"]=="difference" for r in cells)
        parts.append(f'<section id="table-{t}"><div class="section-head"><h2>{t} · {name}</h2>'
                     f'<span class="status">{len(cells)-diffs}/{len(cells)} match</span></div><p class="intro">{METHODS[t]}</p>')
        groups = defaultdict(list)
        for r in cells:
            groups[(r["dataset"],r["backbone"])].append(r)
        for (ds,bb),g in groups.items():
            nd = sum(r["status"]=="difference" for r in g)
            suffix = f" · {nd} differences" if nd else ""
            parts.append(f'<details class="record {"allmatch" if not nd else ""}" {"open" if nd else ""}><summary>'
                         f'{NAMES[ds]} {("/ "+bb) if bb else ""}{suffix}</summary><div class="tablewrap"><table><thead><tr>'
                         '<th>Field</th><th>Paper</th><th>Computed</th><th>Comparison</th><th class="left">Source files</th></tr></thead><tbody>')
            for r in g:
                match=r["status"]=="match"
                refs=r["sources"].split("|")
                links=" ".join(link(f,str(i+1)) for i,f in enumerate(refs))
                val=float(r["computed"])
                disp=f"{val:,g}" if val.is_integer() and abs(val)<1e6 else f"{val:.9f}".rstrip("0").rstrip(".")
                if val.is_integer(): disp=f"{int(val):,}"
                parts.append(f'<tr class="{"ok" if match else "diff"}"><th>{E(r["metric"])}</th><td>{r["paper"]}</td><td>{disp}</td>'
                             f'<td>{"Match" if match else "Differs"}</td><td class="source">{links}</td></tr>')
            parts.append("</tbody></table></div></details>")
        parts.append("</section>")
    nav=" ".join(link("#table-"+t,t) for t in TITLES)
    body=f'''<div class="textpage"><h1>Manuscript audit</h1><p class="intro">Each row links a value transcribed from the supplied manuscript to its archived evidence. Measured values are compared at the precision printed in the paper. Hyperparameters are compared exactly.</p>
<div class="auditnav">{nav}</div><label class="switch"><input id="diffonly" type="checkbox"> Show differences only</label> · {link("tables/audit.csv","Download the audit")}</div>
{"".join(parts)}<script>document.querySelector('#diffonly').onchange=e=>{{document.body.classList.toggle('onlydiff',e.target.checked);if(e.target.checked)document.querySelectorAll('.record:not(.allmatch)').forEach(x=>x.open=true);}}</script>'''
    return page("Manuscript audit",body)


if __name__=="__main__":
    audit=rows("tables/audit.csv")
    if {r["table"] for r in audit}!=set(TITLES):
        raise SystemExit("First generate the complete audit using verify.py --appendix --output tables")
    records=rows("tables/per-seed.csv")
    runs=json.loads((ROOT/"runs.json").read_text(encoding="utf8"))
    (ROOT/"index.html").write_text(make_home(audit,records,runs),encoding="utf8")
    (ROOT/"audit.html").write_text(make_audit(audit),encoding="utf8")
