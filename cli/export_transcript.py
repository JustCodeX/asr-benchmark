"""Write one transcription result out as TXT, MD, HTML and PDF.

Format contract:
  * **HTML** — byte-identical to what the API serves at ``/job/<id>/transcript``
    (bare bundle markup, loadable in the editor under tool/).
  * **PDF**   — the same bundles, printed through headless Chrome with the
    editor's look baked in, so the PDF matches the familiar HTML view.
  * **TXT/MD** — the readable speaker transcript in the project's usual
    ``Speaker X: [a.bs --> c.ds] Text`` shape (consecutive same-speaker segments
    bundled), with a short metadata header. Word/Pages-friendly.

Used by cli/batch_transcribe.py; importable on its own for re-exports.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.bundle_html import result_to_bundle_html, result_to_print_html
from save_transcript import _bundle_segments, _emotion_tag

FORMATS = ("txt", "md", "html", "pdf")

_MODE_LABEL = {
    True:  "Diarize-first (ein Clip pro Sprecher-Turn)",
    False: "ASR-first (Volltranskription, danach Sprecher-Zuordnung)",
}


def hms(seconds: float) -> str:
    """Seconds → ``h:mm:ss`` (or ``mm:ss`` under an hour)."""
    seconds = max(0, int(round(float(seconds))))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _speakers(result: dict) -> list[str]:
    seen: list[str] = []
    for seg in result.get("segments", []):
        sp = str(seg.get("speaker", "SPEAKER_00"))
        if sp not in seen:
            seen.append(sp)
    return seen


def meta_rows(result: dict) -> list[tuple[str, str]]:
    """Header facts shared by all four formats."""
    diarize_first = bool(result.get("handoff_params", {}).get("diarize_first", False))
    duration = float(result.get("audio_duration", 0.0))
    runtime  = float(result.get("runtime", 0.0))
    rtf      = runtime / duration if duration > 0 else 0.0
    speakers = _speakers(result)
    model, model_id = str(result.get("model", "?")), str(result.get("model_id", ""))
    rows = [
        ("Audiodatei", Path(str(result.get("audio_file", "?"))).name),
        ("Länge",      f"{hms(duration)} ({duration:.0f} s)"),
        ("Sprecher",   f"{len(speakers)} erkannt: {', '.join(speakers)}" if speakers else "keine"),
        ("Modell",     f"{model} ({model_id})" if model_id else model),
        ("Modus",      _MODE_LABEL[diarize_first] + " · pyannote-Diarisierung"),
        ("Sprache",    str(result.get("language", "de"))),
        ("Erstellt",   str(result.get("created_at", datetime.now().strftime("%d.%m.%Y %H:%M")))),
    ]
    if runtime:
        rows.append(("Laufzeit", f"{hms(runtime)} (RTF {rtf:.2f})"))
    if result.get("emotion_backend"):
        rows.append(("Emotionslayer", str(result["emotion_backend"])))
    return rows


def build_txt(result: dict) -> str:
    """Plain-text transcript — paste-ready for Word/Pages."""
    title = Path(str(result.get("audio_file", "Transkript"))).stem
    lines = [f"TRANSKRIPT — {title}", "=" * 60, ""]
    lines += [f"{k+':':<14}{v}" for k, v in meta_rows(result)]
    lines += ["", "-" * 60, ""]

    for seg in _bundle_segments(result.get("segments", [])):
        lines.append(
            f"Speaker {seg.get('speaker', 'unknown')}:{_emotion_tag(seg)} "
            f"[{seg.get('start', 0.0)}s --> {seg.get('end', 0.0)}s] "
            f"{seg.get('text', '').strip()}"
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_md(result: dict) -> str:
    """Same content as the TXT, in Markdown."""
    title = Path(str(result.get("audio_file", "Transkript"))).stem
    lines = [f"# Transkript — {title}", "", "| | |", "|---|---|"]
    lines += [f"| **{k}** | {v} |" for k, v in meta_rows(result)]
    lines += ["", "---", ""]

    for seg in _bundle_segments(result.get("segments", [])):
        start, end = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        lines.append(
            f"**{seg.get('speaker', 'unknown')}**{_emotion_tag(seg)} "
            f"· `[{hms(start)} – {hms(end)}]`  "
        )
        lines.append(seg.get("text", "").strip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------
# PDF via headless Chrome
# ------------------------------------------------------------------

_CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]


def find_chrome() -> str:
    """Chrome/Chromium binary for PDF printing, or '' when none is installed."""
    env_bin = os.environ.get("CHROME_BIN", "")
    if env_bin and os.path.exists(env_bin):
        return env_bin
    for path in _CHROME_CANDIDATES:
        if os.path.exists(path):
            return path
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def html_to_pdf(html: str, pdf_path: Path, timeout: float = 180.0) -> bool:
    """Print an HTML string to PDF with headless Chrome.

    Chrome writes the PDF and then (on macOS) frequently fails to exit — it
    keeps background services alive. So instead of waiting for the process, we
    wait for the output file to appear and stop growing, then kill it. Returns
    False when no browser is installed or nothing was written.
    """
    chrome = find_chrome()
    if not chrome:
        return False

    pdf_path = pdf_path.resolve()
    pdf_path.unlink(missing_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="transcript-pdf-"))
    try:
        src = workdir / "print.html"
        src.write_text(html, encoding="utf-8")
        proc = subprocess.Popen(
            [
                chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
                "--no-first-run", "--no-default-browser-check", "--no-service-autorun",
                "--disable-extensions", "--disable-component-update",
                "--disable-background-networking", "--disable-sync",
                "--disable-client-side-phishing-detection",
                "--disable-features=Translate,MediaRouter,OptimizationHints",
                "--no-pdf-header-footer",
                f"--user-data-dir={workdir / 'profile'}",
                f"--print-to-pdf={pdf_path}",
                src.as_uri(),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            deadline, last_size, stable = time.time() + timeout, -1, 0
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                size = pdf_path.stat().st_size if pdf_path.exists() else -1
                stable = stable + 1 if size > 0 and size == last_size else 0
                last_size = size
                if stable >= 5:          # ~1.5 s unchanged → rendering finished
                    break
                time.sleep(0.3)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
        return pdf_path.exists() and pdf_path.stat().st_size > 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ------------------------------------------------------------------

def export(result: dict, outdir: Path, stem: str, formats=FORMATS) -> dict:
    """Write the requested formats into ``outdir``; returns {format: path}."""
    outdir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if "txt" in formats:
        path = outdir / f"{stem}.txt"
        path.write_text(build_txt(result), encoding="utf-8")
        written["txt"] = path

    if "md" in formats:
        path = outdir / f"{stem}.md"
        path.write_text(build_md(result), encoding="utf-8")
        written["md"] = path

    if "html" in formats:
        path = outdir / f"{stem}.html"
        path.write_text(result_to_bundle_html(result, stem), encoding="utf-8")
        written["html"] = path

    if "pdf" in formats:
        path = outdir / f"{stem}.pdf"
        print_html = result_to_print_html(
            result,
            title=stem,
            meta_rows=meta_rows(result),
            footnote="Automatisch erzeugtes Transkript (ASR + Diarisierung) — "
                     "rot markierte Wörter sind Stellen niedriger Modellsicherheit.",
        )
        if html_to_pdf(print_html, path):
            written["pdf"] = path
        else:
            fallback = outdir / f"{stem}.print.html"
            fallback.write_text(print_html, encoding="utf-8")
            written["pdf-fallback"] = fallback
            print(f"  ! PDF nicht erzeugt (kein Chrome/Chromium gefunden oder Druck fehlgeschlagen) "
                  f"— Druckvorlage abgelegt: {fallback.name}")

    return written
