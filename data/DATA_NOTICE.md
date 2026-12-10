# Corpus notice

The files in `data/` are **abridged, paraphrased fixtures** of public Indian statutes and
regulator notifications. They are written so the pipeline, tests and evaluation run
offline and deterministically. They are **not** a substitute for the official text and
are not legal advice.

| Source | Status in corpus | Official text |
|---|---|---|
| Code on Wages, 2019 | in force from 21 Nov 2025 | indiacode.nic.in / labour.gov.in |
| Industrial Relations Code, 2020 | in force from 21 Nov 2025 | indiacode.nic.in / labour.gov.in |
| Code on Social Security, 2020 | in force from 21 Nov 2025 | indiacode.nic.in / labour.gov.in |
| OSH & Working Conditions Code, 2020 | in force from 21 Nov 2025; Central Rules notified 8 May 2026 (draft of 30 Dec 2025 marked `superseded`) | indiacode.nic.in / labour.gov.in |
| UP Dookan Aur Vanijya Adhishthan Adhiniyam, 1962 | 1962 text **and** the 2025 amendment (w.e.f. 19 Nov 2025) — older provisions are marked `superseded` | indiacode.nic.in (U.P. Act No. XXVI of 1962), uplabour.gov.in |
| EPFO / ESIC wage-ceiling and contribution notifications | older ceilings/rates marked `superseded` | epfindia.gov.in, esic.gov.in |

Notes
- Commencement of the four Labour Codes on 21 Nov 2025 was notified by the Ministry of
  Labour and Employment. The **Central Rules** under all four Codes were notified on
  **8 May 2026**; they apply only where the Central Government is the "appropriate
  government". Most private shops and offices are governed by **State rules**, whose
  status and content vary by state. The corpus does not contain UP's rules under the
  Codes, so answers raise a `CENTRAL_RULES_SCOPE` caveat instead of assuming uniform rollout.
- The `draft_rules` status remains in the schema for future draft notifications.
- Section labels on some UP provisions that were inserted/reworded by the 2025 amendment
  are descriptive (e.g. "Penalty provisions (as amended 2025)") rather than numbered.
- `data/samples/` contains inputs for the Obligation Extractor. Files whose name starts
  with `HYPOTHETICAL_` are **synthetic** notifications created only to demo diffing.
- Always verify against the official gazette before acting.
- Dates on historical, now-`superseded` rows where only the year is known (e.g. the 1976
  registration text, pre-2019 ESIC rates) are set to 1 January of that year and are approximate;
  they only drive temporal ordering.
