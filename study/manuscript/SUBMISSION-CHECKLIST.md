# SUBMISSION-CHECKLIST.md

Items a human author must complete before this manuscript is submitted. Nothing here was
guessed; each item is either a value only an author can supply, or a verification step that
needs human judgement or access this session doesn't have. For full context/rationale behind
each item, see `NEEDS-HUMAN.md` in this directory.

1. ~~**Corresponding author email.**~~ Done — `\corres{phema7696@gmail.com}`; P. Hema marked
   corresponding author, both authors' ORCID iDs attached.
2. ~~**CRediT contributions statement.**~~ Done — see `\authorcontributions{...}`.
3. ~~**Funding statement.**~~ Done — confirmed "This research received no external funding."
4. ~~**Conflicts of interest.**~~ Done — confirmed "The authors declare no conflicts of
   interest."
5. ~~**Repository URL and Zenodo DOI.**~~ Partially done — `\dataavailability{...}` now points
   to the GitHub repository's `v1.0` release (tag pushed). **No Zenodo DOI was created**; if
   the journal requires a Zenodo (or equivalent) archival DOI specifically, as opposed to a
   GitHub release, that still needs to be minted by an author with a Zenodo account linked to
   the repository.
6. **Final pdfLaTeX compile.** This session has no genuine pdfTeX installation (only
   `tectonic`); `MDPI.pdf`/`supplementary.pdf` in this repository were built from a sandboxed
   copy with the `pdftex` class option temporarily stripped and the MDPI `.eps` logo swapped
   for a PNG, sandbox-side only. The canonical `main.tex` already has `pdftex` restored and
   needs no further edits — an author with real `pdflatex` (Overleaf or any standard TeX Live
   install) must do the actual submission compile from `main.tex`/`supplementary.tex` as-is.
7. **Reference DOI spot-check.** 31 references were individually verified (title, full author
   list, venue, year, DOI/arXiv id — see `refs_check.csv`); one (`tran2023`) has no resolvable
   DOI despite confirmed venue/authors/IEEE Xplore document number. An author with database
   access should spot-check a sample and decide whether to pad the list toward the
   journal's requested 35–50 range with further verified entries.
8. **Dataset licence confirmation**, three separate questions:
   - EndoVis 2017: both Kaggle mirrors used here list licence as "Unknown"
     (Table~`tab:provenance`); confirm terms against the official registration-gated Robotic
     Instrument Segmentation Challenge release before any further redistribution of
     EndoVis-derived artifacts (checkpoints, cropped frames, etc.).
   - Confirm whether any EndoVis frames reproduced in figures in this paper are compatible
     with publication under the journal's CC BY license, given the "Unknown" mirror licence
     above.
   - Confirm OpenCAS's own redistribution terms for the rebuilt YOLO-format copy included in
     this study's repository.
9. **Co-author approval.** Confirm all co-authors have reviewed and approved this submission,
   including the corrected evaluation protocol and the honest cautionary framing of the
   results (this version supersedes an earlier, desk-rejected submission — see cover letter).
10. **APC / waiver.** Confirm how the Journal of Imaging article processing charge will be
    covered, or whether a waiver will be requested.
