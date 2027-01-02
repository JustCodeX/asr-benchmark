#!/usr/bin/env python3
"""Build a benchmark markdown from the saved transcripts.

    python cli/build_benchmark_table.py [--out FILE] [--audio STEM ...] [--after TS]

Reads the metric block that cli/save_transcript.py writes into every
Transcriptions/*.txt, picks the newest run per (audio, model, mode), and
emits quality tables, resource tables and observations derived from those
numbers.

Every claim in the "Observations" section is computed from the parsed values,
not templated prose — a missing combo shows up as a gap in the tables and is
listed explicitly rather than silently averaged over.
"""
import argparse
import platform
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTIONS = ROOT / "Transcriptions"

MODELS = ["parakeet-int8", "faster-whisper-de", "stable-whisper-small", "whisper-small"]
MODES = [("asrfirst", "ASR-first"), ("diarizefirst", "Diarize-first")]

NAME_RE = re.compile(
    r"^(?P<stem>.+?)_(?P<model>[A-Za-z0-9][A-Za-z0-9.-]*)"
    r"_(?P<order>asrfirst|diarizefirst)"
    r"(?:_emotion[A-Za-z0-9.-]*)?"
    r"_(?P<ts>\d{8}_\d{6})\.txt$"
)


def _num(text: str, pattern: str):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def parse(path: Path) -> dict:
    t = path.read_text(encoding="utf-8")
    return {
        "file":       path.name,
        "rtf":        _num(t, r"^Total RTF:\s+([0-9.]+)"),
        "runtime":    _num(t, r"^Runtime:\s+([0-9.]+)s"),
        "duration":   _num(t, r"^Audio Duration:\s+([0-9.]+)s"),
        "wer":        _num(t, r"^WER:\s+([0-9.]+)"),
        "cer":        _num(t, r"^CER:\s+([0-9.]+)"),
        "der":        _num(t, r"^DER:\s+([0-9.]+)"),
        "wder":       _num(t, r"^WDER:\s+([0-9.]+)"),
        "peak_ram":   _num(t, r"Peak RAM.*?:\s+([0-9]+)\s*MB"),
        "avg_ram":    _num(t, r"Peak RAM.*?Ø\s+([0-9]+)\s*MB"),
        "peak_cpu":   _num(t, r"Peak CPU.*?:\s+([0-9]+)%"),
        "avg_cpu":    _num(t, r"Peak CPU.*?Ø\s+([0-9]+)%"),
        "peak_vram":  _num(t, r"Peak VRAM:\s+([0-9]+)\s*MB"),
        "window_pct": _num(t, r"Sampler window:.*?\(([0-9]+)% covered\)"),
        "cpu_count":  _num(t, r"Peak CPU.*?\(([0-9]+) cores\)"),
    }


def discover(after: str) -> list[str]:
    """Audio stems that have at least one matching transcript."""
    return sorted({m.group("stem") for f in TRANSCRIPTIONS.glob("*.txt")
                   if (m := NAME_RE.match(f.name)) and m.group("model") in MODELS
                   and m.group("ts") >= after})


def collect(stems, after: str) -> dict:
    """{(audio_stem, model, order): parsed} — newest run per combination."""
    newest: dict = {}
    for f in TRANSCRIPTIONS.glob("*.txt"):
        m = NAME_RE.match(f.name)
        if not m or m.group("model") not in MODELS or m.group("ts") < after:
            continue
        if m.group("stem") not in stems:
            continue
        combo = (m.group("stem"), m.group("model"), m.group("order"))
        if combo not in newest or m.group("ts") > newest[combo][0]:
            newest[combo] = (m.group("ts"), f)
    return {k: parse(v[1]) for k, v in newest.items()}


def pct(v, digits=1):
    return "—" if v is None else f"{v * 100:.{digits}f}"


def num(v, digits=3):
    return "—" if v is None else f"{v:.{digits}f}"


def mb(v):
    return "—" if v is None else f"{v:.0f} MB"


def _best(rows, key, lower_is_better=True):
    """Value of the winning row for `key`, or None when nothing is comparable."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return min(vals) if lower_is_better else max(vals)


def _mark(value, best, digits=1, as_pct=True):
    text = pct(value, digits) if as_pct else num(value, digits)
    if value is not None and best is not None and abs(value - best) < 1e-9:
        return f"**{text}**"
    return text


def _hardware() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        chip = platform.processor() or "unknown"
    try:
        p = subprocess.run(["sysctl", "-n", "hw.perflevel0.logicalcpu",
                            "hw.perflevel1.logicalcpu", "hw.memsize"],
                           capture_output=True, text=True, timeout=5).stdout.split()
        cores = f"{p[0]} P-cores + {p[1]} E-cores"
        ram = f"{int(p[2]) / 1024**3:.0f} GB unified memory"
    except Exception:
        cores, ram = "unknown", "unknown"
    return f"**{chip}** ({cores}, {ram})"


def _avg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def observations(data: dict) -> list[str]:
    """Bullets computed from the parsed numbers — no hardcoded conclusions."""
    out: list[str] = []

    # State the evidence base before drawing conclusions from it. On a short
    # clip a single misrecognised word moves the WER by more than the gaps
    # between models, so the bullets below would otherwise read far more
    # confidently than the sample supports.
    eps = {ep for ep, _, _ in data}
    total_audio = sum(
        next((r["duration"] for (e, _, _), r in data.items() if e == ep and r.get("duration")), 0.0)
        for ep in eps
    )
    words = None
    gt_dir = ROOT / "cli" / "groundtruth"
    try:
        words = sum(len(f.read_text(encoding="utf-8").split())
                    for ep in eps if (f := gt_dir / f"{ep}.txt").exists())
    except Exception:
        pass
    dur_txt = f"{total_audio:.0f} s" if total_audio < 60 else f"{total_audio / 60:.0f} min"
    basis = (f"{len(eps)} audio file(s), {dur_txt} in total"
             + (f", ~{words} words of ground truth" if words else ""))
    out.append(f"**Data:** {basis}, {len(data)} runs.\n")
    if total_audio < 300:
        out.append("> ⚠️ **Sample too small for reliable conclusions.** At this audio length, "
                   "a single misrecognised word shifts the WER by more than the "
                   "gaps between the models. The points below describe this one "
                   "run, not properties of the models. That would take more material.\n")

    per_combo: dict = {}          # (model, order) -> rows across episodes
    for (ep, model, order), row in data.items():
        per_combo.setdefault((model, order), []).append(row)

    def combo_avg(model, order, key):
        return _avg(per_combo.get((model, order), []), key)

    # --- ASR-first vs Diarize-first, per model -------------------------------
    out.append("### ASR-first vs. diarize-first per model\n")
    out.append("| Model | Avg WER ASR | Avg WER Diar | Δ WER | Avg RTF ASR | Avg RTF Diar | Avg peak RAM ASR | Avg peak RAM Diar |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    verdicts = []
    for model in MODELS:
        wa, wd = combo_avg(model, "asrfirst", "wer"), combo_avg(model, "diarizefirst", "wer")
        ra, rd = combo_avg(model, "asrfirst", "rtf"), combo_avg(model, "diarizefirst", "rtf")
        ma, md = combo_avg(model, "asrfirst", "peak_ram"), combo_avg(model, "diarizefirst", "peak_ram")
        delta = f"{(wd - wa) * 100:+.1f}" if (wa is not None and wd is not None) else "—"
        out.append(f"| {model} | {pct(wa)} | {pct(wd)} | {delta} | {num(ra)} | {num(rd)} "
                   f"| {mb(ma)} | {mb(md)} |")
        if wa is not None and wd is not None:
            verdicts.append((model, (wd - wa) * 100, ra, rd, ma, md))
    out.append("")

    for model, dwer, ra, rd, ma, md in verdicts:
        cost = ""
        if ra and rd:
            cost = f" at {'the same' if abs(rd - ra) < 0.05 else f'{rd / ra:.2f}x'} RTF"
        ram_note = ""
        if ma and md and abs(md - ma) / ma > 0.10:
            ram_note = f"; peak RAM {ma:.0f} → {md:.0f} MB"
        if dwer < -1.0:
            out.append(f"- **{model}: diarize-first pays off** — WER {abs(dwer):.1f} points better{cost}{ram_note}.")
        elif dwer > 1.0:
            out.append(f"- **{model}: prefer ASR-first** — diarize-first worsens the WER by {dwer:.1f} points{cost}{ram_note}.")
        else:
            out.append(f"- **{model}: no clear winner** — WER differs by only {dwer:+.1f} points{cost}{ram_note}.")
    out.append("")

    # --- overall winners -----------------------------------------------------
    out.append("### Best overall metrics\n")
    labels = {"wer": "WER", "cer": "CER", "der": "DER", "wder": "WDER", "rtf": "RTF"}
    for key in ("wer", "cer", "der", "wder", "rtf"):
        ranked = [(combo, combo_avg(*combo, key)) for combo in per_combo]
        ranked = [(c, v) for c, v in ranked if v is not None]
        if not ranked:
            continue
        (model, order), val = min(ranked, key=lambda x: x[1])
        mode_label = dict(MODES)[order]
        shown = num(val) if key == "rtf" else f"{val * 100:.1f} %"
        others = {k: combo_avg(model, order, k) for k in labels if k != key}
        detail = ", ".join(
            f"{labels[k]} {num(v) if k == 'rtf' else f'{v * 100:.1f} %'}"
            for k, v in others.items() if v is not None
        )
        out.append(f"- **Best {labels[key]}**: {model} {mode_label} — avg {shown} ({detail}).")
    out.append("")

    # --- measurement caveats, tied to what was actually measured -------------
    windows = [r["window_pct"] for r in data.values() if r.get("window_pct") is not None]
    cores = next((r["cpu_count"] for r in data.values() if r.get("cpu_count")), None)
    out.append("### Measurement quality\n")
    if windows:
        out.append(f"- The resource sampling window covers {min(windows):.0f}–{max(windows):.0f} % of the runtime "
                   f"(across {len(windows)} runs); only interpreter start and the top-level imports of "
                   "`cli/transcribe.py` fall outside it.")
    else:
        out.append("- ⚠️ No sampling window found — the transcripts come from a version "
                   "before this instrumentation, so RAM/CPU are only roughly comparable between models.")
    if cores:
        over = [r["file"] for r in data.values()
                if r.get("peak_cpu") is not None and r["peak_cpu"] > cores * 100]
        if over:
            out.append(f"- ⚠️ {len(over)} run(s) report a peak CPU above the ceiling of {cores * 100:.0f} % — "
                       "a sampling spike, average CPU is the reliable value.")
        else:
            out.append(f"- All peak CPU values are below the physical ceiling of {cores * 100:.0f} % "
                       f"({cores:.0f} cores).")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        out.append("- CPU % is **occupancy, not throughput**: P-cores and E-cores count the same, "
                   "so the values cannot be compared with runs on uniform cores (Intel).")
        out.append("- RAM and VRAM come from the same unified memory and must **not be added up**.")
    out.append("- VRAM is only measured in-process. Only parakeet runs in-process; for the Whisper families "
               "the ASR sits in a worker subprocess whose GPU memory is invisible here (`—`).")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="Benchmark.md")
    ap.add_argument("--audio", nargs="+", metavar="STEM", help="audio names without extension (default: all found)")
    ap.add_argument("--after", default="00000000_000000", help="ignore runs older than this timestamp")
    args = ap.parse_args()

    stems = args.audio or discover(args.after)
    data = collect(stems, args.after)
    if not data:
        print("No matching transcripts found — nothing to build.", file=sys.stderr)
        sys.exit(1)

    expected = [(ep, m, o) for ep in stems for m in MODELS for o, _ in MODES]
    missing = [c for c in expected if c not in data]

    L: list[str] = []
    L.append(f"# Benchmark: {len(MODELS)} models, ASR-first vs. diarize-first\n")
    L.append(f"Date: {date.today().isoformat()}  ")
    L.append(f"Hardware: {_hardware()}  ")
    L.append("Metrics in percent, lower is better. Bold = best value in the column.  ")
    L.append("Ground truth: `cli/groundtruth/`  ")
    L.append(f"Models: {', '.join(MODELS)}  ")
    L.append(f"Completeness: {len(data)}/{len(expected)} combinations measured.  ")
    L.append("Generated by `cli/build_benchmark_table.py` from `Transcriptions/`.\n")
    if missing:
        L.append("> ⚠️ **Missing runs** (shown as `—`):  ")
        for ep, m, o in missing:
            L.append(f"> `{ep} / {m} / {dict(MODES)[o]}`  ")
        L.append("")
    L.append("---\n")

    # --- quality per episode -------------------------------------------------
    for ep_key in stems:
        rows = [(m, lbl, data.get((ep_key, m, o))) for m in MODELS for o, lbl in MODES]
        present = [r for _, _, r in rows if r]
        if not present:
            continue
        dur = next((r["duration"] for r in present if r.get("duration")), None)
        dur_txt = f"~{dur / 60:.0f} min" if dur and dur >= 60 else (f"~{dur:.0f} s" if dur else "?")
        L.append(f"## {ep_key} ({dur_txt})\n")
        best = {k: _best(present, k) for k in ("rtf", "wer", "cer", "der", "wder")}
        L.append("| Model | Mode | RTF | WER % | CER % | DER % | WDER % |")
        L.append("|---|---|---:|---:|---:|---:|---:|")
        for model, lbl, r in rows:
            if not r:
                L.append(f"| {model} | {lbl} | — | — | — | — | — |")
                continue
            L.append(f"| {model} | {lbl} "
                     f"| {_mark(r['rtf'], best['rtf'], 3, as_pct=False)} "
                     f"| {_mark(r['wer'], best['wer'])} "
                     f"| {_mark(r['cer'], best['cer'])} "
                     f"| {_mark(r['der'], best['der'])} "
                     f"| {_mark(r['wder'], best['wder'])} |")
        L.append("")
    L.append("---\n")

    # --- resources -----------------------------------------------------------
    L.append("## Resource usage\n")
    L.append("RAM/CPU cover the main process **and** all worker subprocesses (including pyannote).  ")
    L.append("CPU % is summed over all cores; the ceiling is in the column header.  ")
    L.append("VRAM `—` = not measurable (ASR runs in a subprocess) or ≤ 1 MB.\n")
    cores = next((r["cpu_count"] for r in data.values() if r.get("cpu_count")), None)
    ceil_txt = f" (max {cores * 100:.0f} %)" if cores else ""
    L.append(f"| Audio | Model | Mode | RTF | Peak RAM | Avg RAM | Peak CPU{ceil_txt} | Avg CPU | Peak VRAM | Sampling window |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ep_key in stems:
        for model in MODELS:
            for order, lbl in MODES:
                r = data.get((ep_key, model, order))
                if not r:
                    continue
                win = "—" if r["window_pct"] is None else f"{r['window_pct']:.0f} %"
                peak_cpu = "—" if r["peak_cpu"] is None else f"{r['peak_cpu']:.0f} %"
                avg_cpu = "—" if r["avg_cpu"] is None else f"{r['avg_cpu']:.0f} %"
                L.append(f"| {ep_key} | {model} | {lbl} | {num(r['rtf'])} "
                         f"| {mb(r['peak_ram'])} | {mb(r['avg_ram'])} "
                         f"| {peak_cpu} | {avg_cpu} | {mb(r['peak_vram'])} | {win} |")
    L.append("")
    L.append("---\n")

    L.append("## Observations\n")
    L.append("_Every statement below is computed from the numbers in these tables._\n")
    L.extend(observations(data))

    out_path = ROOT / args.out
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Written: {out_path}  ({len(data)}/{len(expected)} combinations)")
    if missing:
        print(f"Missing: {len(missing)} — see the warning in the document.")


if __name__ == "__main__":
    main()
