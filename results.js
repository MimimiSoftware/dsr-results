"use strict";
const records = JSON.parse(document.getElementById("metrics").textContent);
const split = document.getElementById("ds");
const seed = document.getElementById("seed");
const view = document.getElementById("view");
const methods = ["Backbone", "+CP", "+DR", "DSR", "Retrieval only"];
const scores = ["MRR", "H@1", "H@3", "H@10"];

function cell(tag, text, className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = className;
  return el;
}
function update() {
  const ablation = view.value === "arms";
  const columns = ablation ? methods : scores;
  const head = document.getElementById("labels");
  head.replaceChildren(...["Dataset", "Backbone", "Queries", ...columns, "Evidence"]
    .map((label, i) => cell("th", label, i === 1 ? "left" : label === "DSR" ? "em" : "")));
  const table = document.getElementById("mainrows");
  table.replaceChildren();
  for (const option of [...split.options].slice(1)) {
    if (split.value !== "all" && split.value !== option.value) continue;
    for (const backbone of ["TeRDy", "TCompoundE"]) {
      const group = records.filter(r => r.dataset === option.value && r.backbone === backbone &&
        (seed.value === "mean" || seed.value === r.seed));
      const tr = document.createElement("tr");
      const label = cell("th", option.text);
      label.scope = "row";
      tr.append(label, cell("td", backbone, "left"), cell("td", Number(group[0].queries).toLocaleString("en-US")));
      for (const col of columns) {
        const arm = ablation ? col : view.value === "both" ? "DSR" : "Backbone";
        const field = ablation ? "MRR" : col;
        const selected = group.filter(r => r.arm === arm);
        const value = selected.reduce((sum, r) => sum + Number(r[field]), 0) / selected.length;
        tr.append(cell("td", value.toFixed(4), ablation && col === "DSR" ? "em" : ""));
      }
      const td = document.createElement("td");
      const anchor = document.createElement("a");
      anchor.href = "#" + option.value + "-" + backbone;
      anchor.textContent = "Files";
      td.append(anchor);
      tr.append(td);
      table.append(tr);
    }
  }
}
for (const el of [view, split, seed]) el.addEventListener("change", update);
function showEvidence() {
  const el = document.getElementById(location.hash.slice(1));
  if (el instanceof HTMLDetailsElement) el.open = true;
}
window.addEventListener("hashchange", showEvidence);
showEvidence();
