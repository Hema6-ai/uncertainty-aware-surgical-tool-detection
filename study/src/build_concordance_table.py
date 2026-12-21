"""Builds the merged-box vs any-instrument concordance table for the full 46-comparison
family. Reads study/results/corrected_statistics_report.json (merged-box, headline) and
study/results/full_recertification_any_instrument.json (any-instrument). Writes
study/results/concordance_table.json (full 46 rows) and prints the main-text subset (only
the 14 comparisons that survive the full pre-specified rule under merged-box scoring --
i.e. the findings actually claimed in the paper).
"""
import json
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MERGED_PATH = os.path.join(RESULTS_DIR, "corrected_statistics_report.json")
ANY_PATH = os.path.join(RESULTS_DIR, "full_recertification_any_instrument.json")
OUT_PATH = os.path.join(RESULTS_DIR, "concordance_table.json")


def strip_key(s):
    return (s.replace("[any-instrument] ", "")
              .replace("  [one-sample test vs. chance]", "")
              .strip())


def verdict_for(merged_survives, any_survives, merged_sign, any_sign):
    if merged_survives and any_survives:
        return "holds" if merged_sign == any_sign else "changes (sign reverses)"
    if merged_survives and not any_survives:
        return "does not hold under any-instrument"
    if (not merged_survives) and any_survives:
        return "changes (emerges only under any-instrument)"
    return "null under both (no finding either way)"


def main():
    merged = json.load(open(MERGED_PATH))["results"]
    anyinst = json.load(open(ANY_PATH))["results"]

    merged_by_key = {strip_key(r["comparison"]): r for r in merged}
    any_by_key = {strip_key(r["comparison"]): r for r in anyinst}

    assert set(merged_by_key) == set(any_by_key), (
        set(merged_by_key) ^ set(any_by_key))

    rows = []
    for key in merged_by_key:
        m = merged_by_key[key]
        a = any_by_key[key]
        m_survives = bool(m.get("SURVIVES_CORRECTION"))
        # Apply the same pre-specified rule used for the merged-box side (PREREG.md:
        # bootstrap 95% CI excludes 0 AND Holm-corrected p<0.05) -- `sig=="**"` alone only
        # reflects the Holm step-down flag and can be True even when the bootstrap CI still
        # crosses 0, which would otherwise silently loosen the any-instrument criterion
        # relative to the merged-box one.
        a_ci_excludes_zero = not (a["bootstrap_ci95_lo"] <= 0 <= a["bootstrap_ci95_hi"])
        a_holm_significant = a.get("wilcoxon_p_holm_adjusted") is not None and a["wilcoxon_p_holm_adjusted"] < 0.05
        assert a_holm_significant == (a.get("sig") == "**"), (
            "wilcoxon_p_holm_adjusted<0.05 disagrees with the sig flag for " + key)
        a_survives = a_holm_significant and a_ci_excludes_zero
        m_sign = "+" if m["mean_diff"] >= 0 else "-"
        a_sign = "+" if a["mean_diff"] >= 0 else "-"
        rows.append({
            "finding": key,
            "merged_mean_diff": m["mean_diff"],
            "merged_ci95_lo": m["bootstrap_ci95_lo"],
            "merged_ci95_hi": m["bootstrap_ci95_hi"],
            "merged_p_holm": m.get("wilcoxon_p_holm_adjusted"),
            "merged_survives": m_survives,
            "any_instrument_mean_diff": a["mean_diff"],
            "any_instrument_ci95_lo": a["bootstrap_ci95_lo"],
            "any_instrument_ci95_hi": a["bootstrap_ci95_hi"],
            "any_instrument_p_raw": a.get("wilcoxon_p"),
            "any_instrument_p_holm": a.get("wilcoxon_p_holm_adjusted"),
            "any_instrument_survives": a_survives,
            "verdict": verdict_for(m_survives, a_survives, m_sign, a_sign),
        })

    out = {"n_comparisons": len(rows), "rows": rows}
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT_PATH} ({len(rows)} rows)")

    print("\n=== Main-text subset: the 14 findings that survive Holm-Bonferroni under merged-box scoring ===")
    for r in rows:
        if r["merged_survives"]:
            print(f"{r['verdict']:45s}  merged={r['merged_mean_diff']:+.4f} (p_holm={r['merged_p_holm']:.1e})"
                  f"  any-inst={r['any_instrument_mean_diff']:+.4f} (p_raw={r['any_instrument_p_raw']:.1e})"
                  f"  | {r['finding']}")

    print("\n=== Findings that EMERGE only under any-instrument (not claimed in merged-box headline) ===")
    for r in rows:
        if (not r["merged_survives"]) and r["any_instrument_survives"]:
            print(f"  any-inst={r['any_instrument_mean_diff']:+.4f} (p_raw={r['any_instrument_p_raw']:.1e})"
                  f"  | {r['finding']}")

    n_holds = sum(1 for r in rows if r["verdict"] == "holds")
    n_weakens = sum(1 for r in rows if r["verdict"] == "does not hold under any-instrument")
    n_emerges = sum(1 for r in rows if "emerges" in r["verdict"])
    n_reverses = sum(1 for r in rows if "reverses" in r["verdict"])
    n_null = sum(1 for r in rows if "null" in r["verdict"])
    print(f"\nSummary: holds={n_holds} weakens={n_weakens} emerges={n_emerges} reverses={n_reverses} null_both={n_null}")


if __name__ == "__main__":
    main()
