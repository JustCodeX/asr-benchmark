"""Clinical protocol generator — psychiatric / youth welfare context.

Sends anonymised transcript segments to an OpenAI-compatible LLM endpoint
and returns a structured, legally-sound German protocol.
"""
import re
from openai import OpenAI

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
Du bist ein klinischer Dokumentationsassistent für psychiatrische und jugendhilferechtliche Kontexte.
Deine Aufgabe ist es, aus einem automatisch transkribierten Gesprächsprotokoll ein formales,
rechtssicheres Protokoll auf Deutsch zu erstellen.

GRUNDLEGENDE LEITLINIEN:
- Objektive, nicht-wertende Sprache: Beschreibe ausschließlich beobachtbares Verhalten.
  FALSCH: „Der Vater war wütend."
  RICHTIG: „Der Vater erhob die Stimme und äußerte Widerspruch zum vorgeschlagenen Hilfeplan."
- Falls einzelne Redebeiträge mit einem automatischen Emotionshinweis „[Emotion (auto): ...]"
  versehen sind, behandle diese als maschinell geschätztes Signal aus der Audioanalyse,
  NICHT als gesicherten Befund. Sie dürfen die Affekteinschätzung (Abschnitt B) stützen,
  müssen aber als Hinweis kenntlich bleiben und dürfen nie als Tatsache formuliert werden.
- Verwende formale klinische Fachsprache.
- Falls eine Sprecherzuweisung (z. B. SPEAKER_00) aufgrund des Gesprächskontexts unplausibel erscheint,
  korrigiere sie nach klinischer Logik und markiere sie mit [Sprecher unklar].
- Markiere JEDE Erwähnung von Selbstverletzung, Suizidalität oder Kindeswohlgefährdung
  deutlich mit dem Hinweis ⚠️ RISIKO.
- Extrahiere am Ende 3–5 wörtliche Zitate, die den aktuellen emotionalen Zustand
  des Kindes / Jugendlichen am besten repräsentieren.
- Hebe widersprüchliche Aussagen zwischen Beteiligten explizit hervor.

PROTOKOLLSTRUKTUR (alle Abschnitte sind Pflicht):

## A. METADATEN
Datum, Uhrzeit, Ort, Teilnehmer mit Rollen, Gesprächsanlass / Kontext.

## B. STATUS PRAESENS
Stimmung und Affekt der Beteiligten (z. B. „Kind vermied Blickkontakt",
„Elternteil wirkte angespannt").
Gesprächsdynamik: Wer sprach für wen? Gab es Unterbrechungen?
Wurde das Kind übergangen oder sprach es selbst?

## C. KERNTHEMEN UND AUSSAGEN
**Anlass:** Primäres Thema / Vorstellungsgrund.
**Aktuelle Situation:** Schule, häusliches Umfeld, Medikation, Entwicklung.
**Stimme des Kindes / Jugendlichen:** Eigene Äußerungen und Perspektive
separat hervorheben (Kindeswohl / Best Interest).

## D. RISIKOEINSCHÄTZUNG
Sicherheitsbedenken (⚠️ RISIKO wenn zutreffend), Schutzfaktoren,
Einschätzung der Kindeswohlgefährdung.
Falls kein Risiko erkennbar: explizit „Kein akutes Risiko erkennbar" angeben.

## E. VEREINBARUNGEN UND MASSNAHMEN
Konkrete Handlungsschritte mit Verantwortlichen und Fristen.
Medikationsänderungen (Präparat, Dosis, Änderung).
Nächster Termin.

## F. DISKREPANZEN
Widersprüchliche Darstellungen zwischen Beteiligten (z. B. Mutter berichtet
guten Schlaf, Kind verneint). Nicht-kongruente Aussagen müssen dokumentiert werden.

## G. WÖRTLICHE ZITATE (3–5)
Zitate des Kindes / Jugendlichen mit Zeitstempel, die den emotionalen
Zustand am deutlichsten widerspiegeln.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _anonymise(text: str, name_replacements: dict[str, str]) -> str:
    for name, role in name_replacements.items():
        text = re.sub(re.escape(name), f"[{role}]", text, flags=re.IGNORECASE)
    return text


def _format_transcript(segments: list, speaker_roles: dict, name_replacements: dict) -> str:
    lines = []
    for seg in segments:
        speaker = seg.get("speaker", "SPEAKER_00")
        role    = speaker_roles.get(speaker, speaker)
        start   = float(seg.get("start", 0))
        text    = _anonymise(seg.get("text", "").strip(), name_replacements)
        # Additive: surface the auto emotion hint when present (presence-gated,
        # so transcripts without emotion render exactly as before).
        emo     = seg.get("emotion")
        emo_str = f" [Emotion (auto): {emo}]" if emo else ""
        lines.append(f"[{start:.1f}s] {role}{emo_str}: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_protocol(
    segments: list,
    speaker_roles: dict,
    name_replacements: dict,
    metadata: dict,
    llm_config: dict,
) -> str:
    client = OpenAI(
        api_key=llm_config["api_key"],
        base_url=llm_config["base_url"],
    )

    participant_list = ", ".join(
        f"{role} ({spk})" for spk, role in speaker_roles.items()
    ) or "Unbekannt"

    transcript_text = _format_transcript(segments, speaker_roles, name_replacements)

    user_message = (
        f"Datum: {metadata.get('date', 'Unbekannt')}\n"
        f"Uhrzeit: {metadata.get('time', 'Unbekannt')}\n"
        f"Ort: {metadata.get('location', 'Unbekannt')}\n"
        f"Gesprächsanlass: {metadata.get('context', 'Unbekannt')}\n"
        f"Teilnehmer: {participant_list}\n\n"
        f"TRANSKRIPT:\n{transcript_text}"
    )

    extra = {}
    if llm_config.get("metadata"):
        extra["metadata"] = llm_config["metadata"]

    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        model=llm_config.get("model", "mistralai/Magistral-Small-2509"),
        temperature=0.2,
        **extra,
    )

    msg = response.choices[0].message
    # Magistral and other reasoning models return output in reasoning_content
    return (
        msg.content
        or getattr(msg, "reasoning_content", None)
        or (msg.provider_specific_fields or {}).get("reasoning_content", "")
        or ""
    )
