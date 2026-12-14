"""Render a portable local validation report and training charts."""
import csv
from html import escape
import json
from pathlib import Path

from validate import DETECTOR_SCORES, LOSSES, READER_SCORES


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(plt, figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_history(output, histories):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    detector, reader, best = histories
    charts = {}
    channels = {"box_loss": "Box loss", "cls_loss": "Classification loss", "dfl_loss": "Distribution focal loss"}

    def lines(ax, rows, series):
        for label, key in series.items():
            if any(row.get(key) is not None for row in rows):
                ax.plot([row["epoch"] for row in rows], [row.get(key) for row in rows],
                        marker=".", label=label)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
        if ax.lines:
            ax.legend()

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, name in zip(axes, LOSSES, strict=True):
        lines(ax, detector, {"Train": f"train/{name}", "Validation": f"val/{name}"})
        ax.set_title(channels[name])
    charts["detector-loss.png"] = "YOLO11n loss by epoch"
    figure.suptitle(charts["detector-loss.png"])
    save_figure(plt, figure, output / "detector-loss.png")

    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    lines(ax, detector, {score: f"metrics/{score}(B)" for score in DETECTOR_SCORES})
    ax.set_ylabel("Validation score")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    charts["detector-scores.png"] = "YOLO11n validation performance by epoch"
    ax.set_title(charts["detector-scores.png"])
    save_figure(plt, figure, output / "detector-scores.png")

    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    lines(ax, reader, {"Train": "train_loss"})
    ax.set_ylabel("Loss")
    if not ax.lines:
        ax.text(0.5, 0.5, "Training loss was not saved for this run", ha="center", transform=ax.transAxes)
    charts["reader-loss.png"] = "PARSeq-Tiny training loss by epoch"
    ax.set_title(charts["reader-loss.png"])
    save_figure(plt, figure, output / "reader-loss.png")

    labels = {
        "overall_exact_match": "Overall exact match", "tight_exact_match": "Tight exact match",
        "wide_exact_match": "Wide exact match (utility-balanced)", "overall_character_error_rate": "Overall CER",
        "wide_character_error_rate": "Wide CER (utility-balanced)",
    }
    for filename, title, keys in (
        ("reader-accuracy.png", "PARSeq-Tiny validation exact match by epoch", READER_SCORES[:3]),
        ("reader-cer.png", "PARSeq-Tiny validation character error rate by epoch", READER_SCORES[3:]),
    ):
        charts[filename] = title
        figure, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        lines(ax, reader, {labels[key]: key for key in keys})
        for key, line in zip(keys, list(ax.lines), strict=True):
            marker = best.get(key.split("_", 1)[0]) if key.endswith("exact_match") else None
            if marker:
                point = reader[marker - 1][key]
                ax.scatter(marker, point, color=line.get_color(), marker="D", zorder=3)
                ax.annotate(f"Best {key.split('_', 1)[0]}", (marker, point), xytext=(4, 6),
                            textcoords="offset points", fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title)
        ax.set_ylabel("Exact match" if filename == "reader-accuracy.png" else "Character error rate")
        save_figure(plt, figure, output / filename)

    write_csv(output / "detector-history.csv", detector)
    write_csv(output / "reader-history.csv", reader)
    return charts


def table(rows):
    headers = list(dict.fromkeys(key for row in rows for key in row))

    def display(value):
        if value is None:
            return "—"
        return f"{value:.2%}" if isinstance(value, float) else str(value)

    heading = "".join(f"<th scope='col'>{escape(key.replace('_', ' '))}</th>" for key in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(display(row.get(key)))}</td>" for key in headers) + "</tr>"
                   for row in rows)
    return f"<div class='table-wrap'><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>"


def confidence_section(output):
    examples = read_gallery(output, "confidence-examples.json")
    if not examples:
        return ""
    models = dict.fromkeys((row["stage"], row["model"]) for row in examples)
    parts = ["""<h2>Lowest and highest confidence guesses</h2>
<p>Each group ranks photos within one v4 checkpoint. Detector images show the annotated register in green and
the strongest candidate in orange, including candidates below the 25% operating threshold.
For the reader, each example shows the original photo and its crops. Ranking uses the reading from the detector crop
on a verified photo-to-transcription pair. Reader confidence is the geometric mean of decoded token probabilities,
including the end token when emitted. Empty outputs and photos without a detector crop have no reader score.
Confidence scores are uncalibrated.</p>
<p><a href="confidence-examples.json">Confidence example data</a></p>"""]
    for stage, model in models:
        parts.append(f"<h3>{escape(stage.title())} · {escape(model)}</h3>")
        for band in ("Lowest", "Highest"):
            parts.append(f"<h4>{band} confidence</h4><div class='examples'>")
            for row in examples:
                if (row["stage"], row["model"], row["band"]) != (stage, model, band):
                    continue
                caption = f"{row['confidence']:.6%} · {row['source']} · {row['detail']}"
                parts.append(f"<figure><img src='{escape(row['image'], quote=True)}' alt='{escape(caption)}' "
                             f"loading='lazy'><figcaption>{escape(caption)}</figcaption></figure>")
            parts.append("</div>")
    return "".join(parts)


def write_report(output, histories, metrics, provenance):
    charts = plot_history(output, histories)
    figures = "".join(f"<figure><img src='{path}' alt='{escape(title)}' loading='lazy'></figure>"
                      for path, title in charts.items())
    sections = []
    if metrics:
        write_csv(output / "metrics.csv", metrics)
        sections.append("""<h2>Validation split</h2>
<p>Detector AP uses post-NMS boxes at confidence ≥ 0.001. Top-box metrics use confidence ≥ 0.25.
Register coverage divides the overlap by the annotated register area. Only photos with register boxes were labeled.
Reader CER divides total edit distance by total reference characters. Paired views share the same labels.
Full-photo results apply to the verified photo-to-transcription subset. Leading zeros are included in exact match.</p>
<p><a href="metrics.csv">Metrics CSV</a> · <a href="predictions.jsonl">Per-example predictions</a></p>""")
        for stage, title in (("detector", "Register detection"), ("reader", "Crop recognition"),
                             ("pipeline", "Full-photo reading")):
            rows = [row for row in metrics if row["stage"] == stage]
            table_rows = [{key: value for key, value in row.items() if key != "stage"} for row in rows]
            sections.append(f"<h3>{title}</h3>{table([row for row in table_rows if row['group'] == 'all'])}")
            breakdown = [row for row in table_rows if row["group"] != "all"]
            sections.append(f"<details><summary>Group breakdown</summary>{table(breakdown)}</details>")
        sections.append(confidence_section(output))
        failures = read_gallery(output, "failures.json")
        if failures:
            sections.append("<h3>Representative pipeline failures</h3>"
                            "<p>Each image shows the annotated register and prediction, followed by their crops when available.</p>"
                            "<div class='examples'>")
            for item in failures:
                caption = (f"{item['reason']} · {item['source']} · expected {item['expected']} · "
                           f"read {item['predicted'] or '—'}")
                sections.append(f"<figure><img src='{escape(item['image'], quote=True)}' alt='{escape(caption)}' "
                                f"loading='lazy'><figcaption>{escape(caption)}</figcaption></figure>")
            sections.append("</div>")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Watt’s the Meter? v4 validation</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#17202a;background:#f6f7f9;margin:0}}
main{{max-width:1100px;margin:auto;padding:2rem 1.2rem}}
h1,h2,h3{{line-height:1.2}} a{{color:#104d87}} figure{{margin:1rem 0}}
img{{max-width:100%;height:auto;background:#fff}} .table-wrap{{overflow-x:auto;margin:1rem 0}}
table{{width:100%;border-collapse:collapse;background:#fff;font-variant-numeric:tabular-nums}}
th,td{{padding:.45rem .65rem;border:1px solid #dce1e6;text-align:left}} th{{background:#e7edf4}}
summary{{cursor:pointer;color:#104d87}} .examples{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:1rem}}
</style>
<main><h1>Watt’s the Meter? v4 validation</h1>
<h2>Training history</h2><p>Completed epochs from the selected detector and reader runs.
Reader validation loss and training accuracy were not recorded.</p>
<p><a href="detector-history.csv">Detector history CSV</a> · <a href="reader-history.csv">Reader history CSV</a>
 · <a href="provenance.json">Run provenance</a></p>
{figures}{''.join(sections)}</main></html>
""", encoding="utf-8")


def read_gallery(output, name):
    path = output / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
