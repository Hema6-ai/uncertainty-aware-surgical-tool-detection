# Manuscript claims checklist — verify before submission

This is the checklist the Phase 5b instructions asked for: everything in `main.tex` you
(the author) must personally verify, confirm, or fill in before this goes anywhere near a
submission. I (the AI) cannot verify these — they require your judgment, your institutional
knowledge, or information I don't have access to.

## 1. Author/affiliation/correspondence details
- `\corres{}` currently has a placeholder (`[corresponding author email]`). Fill in the real
  corresponding-author email and phone (optional).
- Confirm the author list and order (currently: P. Hema, Sakthi Swarrup J, reused from the
  retracted manuscript's author list) is still correct for this submission.
- Confirm the ORCID iD (`0009-0000-6870-8548`, reused from the old manuscript) is correct and
  current.
- Confirm the affiliation (IIIT Sri City) and department are correct — the old manuscript's
  own audit trail (`audit/CHECKLIST.md`) noted the two authors may not share a department, and
  left it unspecified. Decide if that still applies.

## 2. Author contributions statement
- `\authorcontributions{}` is a placeholder. Fill in per the
  [CRediT taxonomy](http://img.mdpi.org/data/contributor-role-instruction.pdf) — this requires
  your own account of who did the conceptualization, methodology, software, validation,
  formal analysis, writing, etc. I executed essentially all of the code/experiments/analysis
  in this study under your direction; how you want that reflected in CRediT terms (e.g.
  "software" and "formal analysis" attribution) is your call, not mine to assert.

## 3. Funding statement
- Currently says "This research received no external funding." — **confirm this is actually
  true.** If any grant, institutional funding, or compute credits (including any paid Kaggle
  tier, if applicable) funded this work, the funding statement must say so with the funder's
  standard name (check [Crossref Funder Registry](https://search.crossref.org/funding)).

## 4. Data availability — repository URL
- `\dataavailability{}` currently refers to "this work's companion repository" without a URL,
  since this work isn't in a public git repository yet (confirmed: `git status` in the
  project root returns "not a git repository"). Before submission, you need to: (a) decide
  whether/how to publish the `study/` directory publicly (GitHub, Zenodo, OSF, etc.), (b) get
  a permanent URL/DOI for it, and (c) put that URL in this section. Do not submit with a
  dangling self-reference.
- **Also before publishing anything publicly**: `C:\Users\hema0\Downloads\health\kaggle(sofi).json`
  sits directly in the project root and contains a live Kaggle API key (for the `sofiyatentu`
  account). This is not inside `study/` and so wouldn't be swept up by publishing just that
  folder, but if you ever publish or git-init the whole `health/` directory, this file must
  be removed or gitignored first. I flagged this but did not delete it myself, since I don't
  make that judgment call unilaterally.

## 5. AI-use declaration
- `\acknowledgments{}` contains a draft AI-use declaration describing Claude's role in this
  study (code, experiments, analysis, **and** drafting this manuscript's text). MDPI requires
  this disclosure to be accurate and complete for any GenAI use in study design, data
  collection, analysis, or interpretation — which, given how this study was actually produced,
  is extensive. Read the current draft critically: is it honest about the actual division of
  labor? Does it match what the Journal of Imaging editorial office will expect given how
  thoroughly AI was involved here? This is a genuinely unusual case (a human-directed,
  AI-executed empirical study) and the declaration should not understate that.

## 6. Conflicts of interest
- Currently states no conflicts. Confirm this is true for both authors.

## 7. Citations needing final verification
I verified these via web search and they are real, checkable sources (not fabricated), but
several have details I could not fully confirm from search snippets alone — **check each of
these against its DOI/arXiv page directly before submission:**

| Citation key | What to verify |
|---|---|
| `tran2023` | IEEE Xplore document ID 10227217 (ICSSE 2023) — I could not retrieve its DOI from search; get it from the IEEE Xplore page directly. |
| `akola2023` | arXiv:2310.04829 — I found this paper via search but could not fully confirm the author names from the snippets; verify author list from the arXiv page before citing. |
| `iccvw2023ensemble` | ICCVW 2023, DOI 10.1109/ICCVW60793.2023.00434 — author names not confirmed from search; verify from the IEEE Xplore page. |
| `park2023acls` | arXiv:2308.11911 — verify full author list from the arXiv page (search results confirmed the paper and venue but not every author name). |
| `liu2023class` | arXiv:2211.15088 — same caveat as above. |
| `murugesan2023` | Journal version DOI 10.1016/j.media.2023.102826 — a search result flagged a possible discrepancy between the cited 2023 volume/DOI and a 2024 date on the PDF header; verify the actual publication year on ScienceDirect before citing. |
| `jocher2023` | "Accessed on 1 December 2026" is a placeholder date I inserted — update to the actual date you access/verify the Ultralytics YOLOv8 repository. |

All other citations (`ran2023`, `lemay2022`, `andeol2023`, `timans2024`, `yoon2023`,
`gal2016`, `lakshminarayanan2017`, `guo2017`, `ovadia2019`, `vovk2005`, `allan2019`) had
their DOI/arXiv ID and full author list confirmed directly during research for this
manuscript.

## 8. LaTeX compilation
- **I could not compile this manuscript** — no LaTeX distribution (`pdflatex`) is installed
  in this environment. I checked brace/environment balance programmatically (all balanced),
  but that is not the same as a real compile. Before submission: compile `main.tex` yourself
  (Overleaf is the easiest path — upload `study/manuscript/` as a project, or use the
  Overleaf MDPI template link MDPI's own LaTeX guidance page provides) and fix any errors
  that surface. Pay particular attention to the `\input{tables/table_*.tex}` lines and the
  `\includegraphics{figures/fig10.png}` line — verify all relative paths resolve correctly
  from wherever you compile from.

## 9. Content checks — are the claims actually what the data shows?
I wrote every quantitative claim in this manuscript by reading the actual generated numbers
in `study/RESULTS.md`, `study/results/statistics_report.json`, and
`study/results/corrected_statistics_report.json` — but you should independently re-check the
Results and Discussion sections against those files yourself before trusting this manuscript
to represent the study accurately. In particular:
- Section 4.1 ("13/44 comparisons survive correction") — cross-check against
  `study/results/corrected_statistics_table.csv`.
- Every effect size and CI quoted in Sections 4.2–4.8 — cross-check against the specific rows
  in `study/results/statistics_report.json` / `corrected_statistics_report.json`.
- The Discussion section's interpretive claims (e.g., about *why* ensembling works on EndoVis
  but not OpenCAS) are my inferences from the data pattern, not independently tested
  hypotheses — read them as plausible explanations I'm offering, not confirmed mechanisms,
  and soften/remove any you're not comfortable asserting as the paper's own voice.

## 10. Title and framing
- The title ("...A Sequence-Grouped, Pre-Registered Evaluation with Mostly Negative Results")
  was chosen to match your explicit framing instruction ("a cautionary, well-powered,
  sequence-grouped evaluation... not a method proposal"). Confirm you're happy with this
  framing before submission — it's an unusual title for a journal submission and some venues'
  editors react differently to overtly "negative results" framing in the title itself versus
  in the abstract/discussion only. Consider whether Journal of Imaging's editorial norms
  favor a more neutral title with the negative-results framing kept to the abstract.
