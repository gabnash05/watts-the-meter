"""Write the comparison scorecards, matrix, and confidence galleries."""
import csv
from html import escape

from common import DETECTORS, READERS, write_json

RATES = {"map50", "map50_95", "coverage_rate", "localization_rate", "miss_rate", "accuracy", "cer"}
NAMES = {model.id: model.label for model in (*DETECTORS, *READERS)}


def table(rows, fields):
    headings = "".join(f"<th scope='col'>{escape(title)}</th>" for _, title in fields)

    def display(row, key):
        value = row.get(key)
        if value is None:
            return "—"
        if key in RATES:
            return f"{value:.2%}"
        return escape(str(NAMES.get(value, value)))

    cells = ["<tr>" + "".join(f"<td>{display(row, key)}</td>" for key, _ in fields) + "</tr>" for row in rows]
    return f"<div class='scroll'><table><thead><tr>{headings}</tr></thead><tbody>{''.join(cells)}</tbody></table></div>"


def matrix(metrics):
    cells = {(row["detector"], row["model"]): row for row in metrics
             if row["stage"] == "pipeline" and row["group"] == "all"}
    rows = []
    for detector in DETECTORS:
        row = {"detector": detector.id}
        for reader in READERS:
            score = cells[detector.id, reader.id]
            row[reader.id] = f"{score['exact']}/{score['n']} ({score['accuracy']:.1%})"
        rows.append(row)
    return table(rows, [("detector", "Detector / Reader"), *((model.id, model.label) for model in READERS)])


def galleries(gallery):
    fragments = []
    for model in (*DETECTORS, *READERS):
        fragments.append(f"<h3>{escape(model.label)}</h3>")
        for band in ("Lowest", "Highest"):
            rows = [r for r in gallery if r["model"] == model.id and r["band"] == band]
            fragments.append(f"<h4>{band} confidence</h4>")
            if not rows:
                fragments.append("<p>No scored example in this band.</p>")
                continue
            fragments.append("<div class='gallery'>")
            for row in rows:
                caption = escape(f"{row['confidence']:.5%} · {row['source']} · {row['detail']}")
                fragments.append(f"<figure><img src='{escape(row['image'], quote=True)}' alt='{caption}' "
                                 f"loading='lazy'><figcaption>{caption}</figcaption></figure>")
            fragments.append("</div>")
    return "".join(fragments)


def write_report(output, audit, metrics, gallery):
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in metrics for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metrics)
    write_json(output / "confidence-examples.json", gallery)
    summaries = []
    for stage, title, fields in (
        ("detector", "Detection", [("map50", "mAP50"), ("map50_95", "mAP50–95"),
                                   ("localization_rate", "IoU ≥ 0.50"), ("coverage_rate", "Coverage ≥ 95%"),
                                   ("misses", "Misses"), ("miss_rate", "Miss rate")]),
        ("reader", "Annotated-crop recognition", [("exact", "Exact"), ("accuracy", "Exact match"), ("cer", "CER")]),
        ("pipeline", "Full-photo breakdown", [("exact", "Exact"), ("accuracy", "Exact match"), ("cer", "CER")]),
    ):
        rows = [row for row in metrics if row["stage"] == stage]
        columns = [("model", "Model"), ("group", "Group"), ("n", "Samples"), *fields]
        if stage == "pipeline":
            columns = [("detector", "Detector"), *columns]
        summaries.append(f"<h2>{title}</h2>{table([r for r in rows if r['group'] == 'all'], columns)}")
        summaries.append(f"<details><summary>Breakdown</summary>"
                         f"{table([r for r in rows if r['group'] != 'all'], columns)}</details>")
    limitations = "".join(f"<li>{escape(message)}</li>" for message in audit["limitations"])
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Watt’s the Meter? Model comparison</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#17202a;background:#f7f8fb;margin:0}}
main{{max-width:1120px;margin:auto;padding:2rem 1.2rem}}a{{color:#104d87}}
.scroll{{overflow-x:auto;margin:1rem 0}}
table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}
th,td{{padding:.45rem .65rem;border:1px solid #d9e0e8;text-align:left}}th{{background:#e6edf5}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem}}
figure{{margin:0}}img{{max-width:100%;height:auto}}
</style>
<main><h1>Watt’s the Meter? Model comparison</h1>
<p>The shared validation split contains {len(audit['photos']):,} detector photos, {len(audit['readings']):,}
annotated crops, and {len(audit['pairs']):,} verified photo–reading pairs. Training sets and recipes vary by checkpoint.</p>
<p><a href="audit.json">Audit and model fingerprints</a> · <a href="metrics.csv">Metrics CSV</a> ·
<a href="predictions.jsonl">Per-example predictions</a> · <a href="confidence-examples.json">Gallery metadata</a></p>
<ul>{limitations}</ul>
<h2>Full-photo exact match</h2>
<p>Each cell uses the same originals. Missing detector crops and invalid readings count as incorrect.</p>
{matrix(metrics)}
<p>RF-DETR Nano ran on CPU. The other checkpoints ran on the laptop GPU. Detection AP uses candidates from confidence 0.001. Top-box metrics use 0.25. CER is total character edits divided
by reference characters. Exact match includes leading zeros.</p>
{''.join(summaries)}
<h2>Confidence galleries</h2>
<p>Detector galleries show candidate boxes in orange and references in green. Reader guesses use the v4 shared
detector crops. PARSeq confidence uses the geometric mean of decoded token probabilities, and PaddleOCR uses its
own recognition score. Ranks are within each checkpoint.</p>
{galleries(gallery)}</main></html>
""", encoding="utf-8")
