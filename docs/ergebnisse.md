# Ergebnisse: 4 Modelle, ASR-first gegen Diarize-first

Stand: 2026-09-07  
Hardware: **Apple M1** (4 P-Cores + 4 E-Cores, 16 GB Unified Memory) — nativ, kein Docker.  
Metriken als Prozentwerte, niedrigere Werte = besser. Fett = bester Wert der Spalte.  
Material: vier Folgen des Podcasts „Die Paartherapie“ (167 min, je vier Stimmen), Referenz von Hand korrigiert. Audio, Transkripte und Referenzen sind urheberrechtlich geschützt und liegen deshalb nicht im Repo.  
Modelle: parakeet-int8, faster-whisper-de, stable-whisper-small, whisper-small  
Vollständigkeit: 32/32 Kombinationen gemessen.  
Erzeugt von `cli/build_benchmark_table.py` aus `Transcriptions/`.

---

## E1 – Mein Partner übernimmt keine Verantwortung (~34 min)

| Modell | Modus | RTF | WER % | CER % | DER % | WDER % |
|---|---|---:|---:|---:|---:|---:|
| parakeet-int8 | ASR-first | **0.571** | 19.7 | 14.7 | 6.4 | 7.0 |
| parakeet-int8 | Diarize-first | 0.589 | 10.8 | 6.7 | 7.4 | **6.4** |
| faster-whisper-de | ASR-first | 0.840 | 8.9 | 7.3 | 8.1 | 7.6 |
| faster-whisper-de | Diarize-first | 1.396 | **6.9** | **4.6** | 9.7 | 7.7 |
| stable-whisper-small | ASR-first | 0.797 | 9.9 | 5.9 | 5.8 | 7.1 |
| stable-whisper-small | Diarize-first | 1.022 | 13.0 | 7.6 | 7.8 | 8.4 |
| whisper-small | ASR-first | 0.793 | 8.7 | **4.6** | **5.7** | 8.5 |
| whisper-small | Diarize-first | 0.921 | 12.6 | 7.0 | 10.9 | 8.8 |

## E2 – Wenn aus Liebe Gleichgültigkeit wird (~49 min)

| Modell | Modus | RTF | WER % | CER % | DER % | WDER % |
|---|---|---:|---:|---:|---:|---:|
| parakeet-int8 | ASR-first | **0.571** | 20.9 | 16.3 | 8.7 | 3.3 |
| parakeet-int8 | Diarize-first | 0.589 | 10.5 | 6.3 | 4.4 | **2.9** |
| faster-whisper-de | ASR-first | 0.837 | 6.1 | 4.7 | 4.1 | 3.4 |
| faster-whisper-de | Diarize-first | 1.273 | **5.2** | **3.2** | 6.7 | 3.7 |
| stable-whisper-small | ASR-first | 0.786 | 7.8 | 3.9 | **3.6** | **2.9** |
| stable-whisper-small | Diarize-first | 0.973 | 10.4 | 6.3 | 5.5 | 3.8 |
| whisper-small | ASR-first | 0.786 | 10.1 | 5.6 | 5.7 | 5.1 |
| whisper-small | Diarize-first | 0.876 | 10.4 | 5.9 | 9.9 | 4.7 |

## E3 – Ziehen sich Gegensätze wirklich an? (~39 min)

| Modell | Modus | RTF | WER % | CER % | DER % | WDER % |
|---|---|---:|---:|---:|---:|---:|
| parakeet-int8 | ASR-first | **0.577** | 20.5 | 15.6 | 4.5 | 3.3 |
| parakeet-int8 | Diarize-first | 0.593 | 15.6 | 11.2 | 4.7 | **2.9** |
| faster-whisper-de | ASR-first | 0.850 | 14.0 | 12.0 | 9.1 | 3.8 |
| faster-whisper-de | Diarize-first | 1.366 | **10.1** | **7.8** | 5.5 | 4.2 |
| stable-whisper-small | ASR-first | 0.808 | 13.3 | 8.6 | **3.3** | 3.1 |
| stable-whisper-small | Diarize-first | 1.030 | 15.9 | 10.2 | 5.3 | 4.8 |
| whisper-small | ASR-first | 0.807 | 15.9 | 10.6 | 3.4 | 5.5 |
| whisper-small | Diarize-first | 0.974 | 15.6 | 10.1 | 8.2 | 5.4 |

## E4 – Nach dem Kind ist alles anders (~45 min)

| Modell | Modus | RTF | WER % | CER % | DER % | WDER % |
|---|---|---:|---:|---:|---:|---:|
| parakeet-int8 | ASR-first | **0.577** | 17.2 | 12.1 | 4.9 | 3.7 |
| parakeet-int8 | Diarize-first | 0.596 | 11.6 | 7.1 | **3.9** | 3.3 |
| faster-whisper-de | ASR-first | 0.857 | 8.4 | 6.4 | **3.9** | 3.9 |
| faster-whisper-de | Diarize-first | 1.360 | **6.9** | **4.3** | 5.7 | 3.2 |
| stable-whisper-small | ASR-first | 0.802 | 11.6 | 7.3 | 4.1 | **3.1** |
| stable-whisper-small | Diarize-first | 1.015 | 12.5 | 7.0 | 4.7 | 3.8 |
| whisper-small | ASR-first | 0.793 | 14.4 | 9.4 | 8.1 | 6.1 |
| whisper-small | Diarize-first | 0.960 | 13.3 | 7.6 | 9.5 | 5.3 |

---

## Ressourcenauslastung

RAM/CPU umfassen Hauptprozess **und** alle Worker-Subprozesse (inkl. pyannote).  
CPU % ist über alle Kerne summiert; das Ceiling steht in der Spaltenüberschrift.  
VRAM `—` = nicht messbar (ASR läuft im Subprozess) oder ≤ 1 MB.

| Episode | Modell | Modus | RTF | Peak RAM | Ø RAM | Peak CPU (max 800 %) | Ø CPU | Peak VRAM | Messfenster |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | parakeet-int8 | ASR-first | 0.571 | 3617 MB | 3536 MB | 571 % | 258 % | 519 MB | 100 % |
| E1 | parakeet-int8 | Diarize-first | 0.589 | 2626 MB | 1881 MB | 708 % | 282 % | 526 MB | 100 % |
| E1 | faster-whisper-de | ASR-first | 0.840 | 2732 MB | 1561 MB | 782 % | 416 % | — | 100 % |
| E1 | faster-whisper-de | Diarize-first | 1.396 | 2603 MB | 1824 MB | 783 % | 399 % | — | 100 % |
| E1 | stable-whisper-small | ASR-first | 0.797 | 2667 MB | 1513 MB | 784 % | 355 % | — | 100 % |
| E1 | stable-whisper-small | Diarize-first | 1.022 | 2931 MB | 1729 MB | 784 % | 298 % | — | 100 % |
| E1 | whisper-small | ASR-first | 0.793 | 3199 MB | 1682 MB | 785 % | 352 % | — | 100 % |
| E1 | whisper-small | Diarize-first | 0.921 | 2830 MB | 1642 MB | 785 % | 553 % | — | 100 % |
| E2 | parakeet-int8 | ASR-first | 0.571 | 3762 MB | 3482 MB | 586 % | 257 % | 519 MB | 100 % |
| E2 | parakeet-int8 | Diarize-first | 0.589 | 2890 MB | 1709 MB | 716 % | 281 % | 519 MB | 100 % |
| E2 | faster-whisper-de | ASR-first | 0.837 | 3330 MB | 1397 MB | 781 % | 417 % | — | 100 % |
| E2 | faster-whisper-de | Diarize-first | 1.273 | 2603 MB | 1699 MB | 782 % | 401 % | — | 100 % |
| E2 | stable-whisper-small | ASR-first | 0.786 | 2832 MB | 1382 MB | 785 % | 355 % | — | 100 % |
| E2 | stable-whisper-small | Diarize-first | 0.973 | 3195 MB | 1668 MB | 784 % | 305 % | — | 100 % |
| E2 | whisper-small | ASR-first | 0.786 | 3216 MB | 1491 MB | 784 % | 353 % | — | 100 % |
| E2 | whisper-small | Diarize-first | 0.876 | 2667 MB | 1447 MB | 782 % | 547 % | — | 100 % |
| E3 | parakeet-int8 | ASR-first | 0.577 | 3812 MB | 3563 MB | 585 % | 261 % | 519 MB | 100 % |
| E3 | parakeet-int8 | Diarize-first | 0.593 | 2602 MB | 1843 MB | 714 % | 284 % | 526 MB | 100 % |
| E3 | faster-whisper-de | ASR-first | 0.850 | 3036 MB | 1549 MB | 783 % | 423 % | — | 100 % |
| E3 | faster-whisper-de | Diarize-first | 1.366 | 2590 MB | 1815 MB | 785 % | 403 % | — | 100 % |
| E3 | stable-whisper-small | ASR-first | 0.808 | 2965 MB | 1577 MB | 787 % | 359 % | — | 100 % |
| E3 | stable-whisper-small | Diarize-first | 1.030 | 2902 MB | 1820 MB | 783 % | 299 % | — | 100 % |
| E3 | whisper-small | ASR-first | 0.807 | 3054 MB | 1601 MB | 785 % | 360 % | — | 100 % |
| E3 | whisper-small | Diarize-first | 0.974 | 3048 MB | 1697 MB | 785 % | 570 % | — | 100 % |
| E4 | parakeet-int8 | ASR-first | 0.577 | 3738 MB | 3490 MB | 578 % | 262 % | 519 MB | 100 % |
| E4 | parakeet-int8 | Diarize-first | 0.596 | 2359 MB | 1616 MB | 721 % | 288 % | 519 MB | 100 % |
| E4 | faster-whisper-de | ASR-first | 0.857 | 3060 MB | 1568 MB | 782 % | 417 % | — | 100 % |
| E4 | faster-whisper-de | Diarize-first | 1.360 | 2689 MB | 1870 MB | 783 % | 402 % | — | 100 % |
| E4 | stable-whisper-small | ASR-first | 0.802 | 2803 MB | 1531 MB | 784 % | 358 % | — | 100 % |
| E4 | stable-whisper-small | Diarize-first | 1.015 | 2799 MB | 1740 MB | 784 % | 303 % | — | 100 % |
| E4 | whisper-small | ASR-first | 0.793 | 3146 MB | 1693 MB | 783 % | 362 % | — | 100 % |
| E4 | whisper-small | Diarize-first | 0.960 | 2824 MB | 1690 MB | 783 % | 568 % | — | 100 % |

---

## Beobachtungen

_Alle Aussagen unten sind aus den Zahlen dieser Tabellen berechnet._

**Datenbasis:** 4 Audios, 167 min gesamt, ~31774 Wörter Ground Truth, 32 Läufe.

### ASR-first vs. Diarize-first je Modell

| Modell | Ø WER ASR | Ø WER Diar | Δ WER | Ø RTF ASR | Ø RTF Diar | Ø Peak RAM ASR | Ø Peak RAM Diar |
|---|---:|---:|---:|---:|---:|---:|---:|
| parakeet-int8 | 19.6 | 12.1 | -7.4 | 0.574 | 0.592 | 3732 MB | 2619 MB |
| faster-whisper-de | 9.4 | 7.3 | -2.1 | 0.846 | 1.349 | 3040 MB | 2621 MB |
| stable-whisper-small | 10.7 | 13.0 | +2.3 | 0.798 | 1.010 | 2817 MB | 2957 MB |
| whisper-small | 12.3 | 13.0 | +0.7 | 0.795 | 0.933 | 3154 MB | 2842 MB |

- **parakeet-int8: Diarize-first lohnt sich** — WER 7.4 Punkte besser bei gleichem RTF; Peak RAM 3732 → 2619 MB.
- **faster-whisper-de: Diarize-first lohnt sich** — WER 2.1 Punkte besser bei 1.59x RTF; Peak RAM 3040 → 2621 MB.
- **stable-whisper-small: ASR-first vorziehen** — Diarize-first verschlechtert den WER um 2.3 Punkte bei 1.27x RTF.
- **whisper-small: kein klarer Modus-Vorteil** — WER-Differenz nur +0.7 Punkte bei 1.17x RTF.

### Beste Gesamt-Metriken

- **Bester WER**: faster-whisper-de Diarize-first — Ø 7.3 % (CER 5.0 %, DER 6.9 %, WDER 4.7 %, RTF 1.349).
- **Bester CER**: faster-whisper-de Diarize-first — Ø 5.0 % (WER 7.3 %, DER 6.9 %, WDER 4.7 %, RTF 1.349).
- **Bester DER**: stable-whisper-small ASR-first — Ø 4.2 % (WER 10.7 %, CER 6.4 %, WDER 4.0 %, RTF 0.798).
- **Bester WDER**: parakeet-int8 Diarize-first — Ø 3.9 % (WER 12.1 %, CER 7.8 %, DER 5.1 %, RTF 0.592).
- **Bester RTF**: parakeet-int8 ASR-first — Ø 0.574 (WER 19.6 %, CER 14.7 %, DER 6.1 %, WDER 4.3 %).

### Messgüte

- Ressourcen-Messfenster deckt 100 % der Runtime ab (über 32 Läufe); nur Interpreter-Start und die Top-Level-Imports von `cli/transcribe.py` liegen ausserhalb.
- Alle Peak-CPU-Werte liegen unter dem physikalischen Ceiling von 800 % (8 Kerne).
- CPU % ist **Belegung, kein Durchsatz**: P- und E-Cores zählen gleich viel, die Werte sind daher nicht mit Läufen auf homogenen Kernen (Intel) vergleichbar.
- RAM und VRAM stammen aus demselben Unified Memory und dürfen **nicht addiert** werden.
- VRAM wird nur in-process gemessen. Nur parakeet läuft in-process; bei den Whisper-Familien sitzt die ASR in einem Worker-Subprozess, dessen GPU-Speicher hier unsichtbar ist (`—`).
