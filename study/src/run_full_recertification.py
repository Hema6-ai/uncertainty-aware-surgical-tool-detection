"""Full 46-comparison-family re-certification under any-instrument correctness, matching
run_statistics.py's exact grouping/pooling logic comparison-for-comparison (same cluster
bootstrap by held-out sequence, 10,000 resamples, same Holm-Bonferroni family of 46) but with
every AUROC/ECE recomputed against the any-instrument IoU label instead of the merged-box IoU.

Comparisons 1 (label smoothing), 2 (ensembling, pooled across all lambda), 4 (architecture),
and 6 (cross-dataset shift) need only study/results/sensitivity_results.json (the 960-task
native+cross grid at all 4 lambda values, already complete). Comparisons 3 (temperature
scaling), 5 (MC-Dropout mean-conf), 7 (perturbations sev3), 8/9 (TTA), 10 (MC-Dropout
variance) additionally need study/results/gapfill_sensitivity_results.json -- if that file
doesn't exist yet (the background re-inference job is still running), those comparisons are
reported as "pending", never fabricated or approximated.

Holm-Bonferroni correction is applied ONLY once all 46 raw p-values are available -- applying
it to a partial family would be statistically wrong (the correction depends on the full
family's p-value ranking). With a partial family, this script reports raw (uncorrected)
p-values and CIs for the comparisons it can compute, and marks correction as "pending full
family" in the output.
"""
import os
import sys
import json
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_statistics import paired_test, N_BOOTSTRAP, RNG_SEED
import metrics as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
SENSITIVITY_PATH = os.path.join(RESULTS_DIR, "sensitivity_results.json")
GAPFILL_PATH = os.path.join(RESULTS_DIR, "gapfill_sensitivity_results.json")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "full_recertification_any_instrument.json")


def load_native_cross():
    raw = json.load(open(SENSITIVITY_PATH))
    native = {}
    cross = {}
    for v in raw.values():
        key = (v["dataset"], v["held_out_sequence"], v["seed"], v["label_smoothing_lambda"], v["arch"])
        if v["kind"] == "native":
            native[key] = v
        else:
            cross[key] = v
    return native, cross


def cell_auroc(cell, iou_field):
    confs = np.array([p["confidence"] for p in cell["predictions"]])
    ious = np.array([p[iou_field] for p in cell["predictions"]])
    return M.error_detection_auroc(confs, ious)


def comparison_1_label_smoothing(native):
    datasets = sorted({k[0] for k in native})
    archs = sorted({k[4] for k in native})
    out = []
    for dataset in datasets:
        for arch in archs:
            keys = [k for k in native if k[0] == dataset and k[4] == arch]
            held_outs = sorted({k[1] for k in keys})
            seeds = sorted({k[2] for k in keys})
            lambdas = sorted({k[3] for k in keys})
            for lam in [l for l in lambdas if l != 0.0]:
                seq_diffs = defaultdict(list)
                for ho in held_outs:
                    for seed in seeds:
                        base = native.get((dataset, ho, seed, 0.0, arch))
                        treat = native.get((dataset, ho, seed, lam, arch))
                        if base is None or treat is None:
                            continue
                        a_base = cell_auroc(base, "any_instrument_iou")
                        a_treat = cell_auroc(treat, "any_instrument_iou")
                        if a_base is None or a_treat is None:
                            continue
                        seq_diffs[ho].append(a_treat - a_base)
                if seq_diffs:
                    out.append(paired_test(seq_diffs,
                        f"[any-instrument] {dataset} {arch}: AUROC(lam={lam}) - AUROC(lam=0.0)"))
    return out


def comparison_2_ensembling(native):
    datasets = sorted({k[0] for k in native})
    archs = sorted({k[4] for k in native})
    out = []
    for dataset in datasets:
        for arch in archs:
            keys = [k for k in native if k[0] == dataset and k[4] == arch]
            held_outs = sorted({k[1] for k in keys})
            seeds = sorted({k[2] for k in keys})
            lambdas = sorted({k[3] for k in keys})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for lam in lambdas:
                    cells = [native.get((dataset, ho, s, lam, arch)) for s in seeds]
                    if any(c is None for c in cells):
                        continue
                    native_aurocs = [cell_auroc(c, "any_instrument_iou") for c in cells]
                    native_aurocs = [a for a in native_aurocs if a is not None]
                    if not native_aurocs:
                        continue
                    by_filename = [{p["filename"]: p for p in c["predictions"]} for c in cells]
                    filenames = sorted(by_filename[0].keys())
                    if not all(set(d.keys()) == set(filenames) for d in by_filename):
                        continue
                    ens_confs, ens_ious = [], []
                    for fname in filenames:
                        per_seed = [d[fname] for d in by_filename]
                        confs = [p["confidence"] for p in per_seed]
                        ious = [p["any_instrument_iou"] for p in per_seed]
                        ens_confs.append(float(np.mean(confs)))
                        ens_ious.append(ious[int(np.argmax(confs))])
                    ens_auroc = M.error_detection_auroc(np.array(ens_confs), np.array(ens_ious))
                    if ens_auroc is None:
                        continue
                    seq_diffs[ho].append(ens_auroc - float(np.mean(native_aurocs)))
            if seq_diffs:
                out.append(paired_test(seq_diffs,
                    f"[any-instrument] {dataset} {arch}: AUROC(5-seed ensemble) - AUROC(mean native seed)"))
    return out


def comparison_4_architecture(native):
    datasets = sorted({k[0] for k in native})
    out = []
    for dataset in datasets:
        keys = [k for k in native if k[0] == dataset]
        held_outs = sorted({k[1] for k in keys})
        seeds = sorted({k[2] for k in keys})
        seq_diffs = defaultdict(list)
        for ho in held_outs:
            for seed in seeds:
                s = native.get((dataset, ho, seed, 0.0, "yolov8s"))
                m = native.get((dataset, ho, seed, 0.0, "yolov8m"))
                if s is None or m is None:
                    continue
                a_s = cell_auroc(s, "any_instrument_iou")
                a_m = cell_auroc(m, "any_instrument_iou")
                if a_s is None or a_m is None:
                    continue
                seq_diffs[ho].append(a_m - a_s)
        if seq_diffs:
            out.append(paired_test(seq_diffs,
                f"[any-instrument] {dataset}: AUROC(yolov8m, lam=0.0) - AUROC(yolov8s, lam=0.0)"))
    return out


def comparison_6_cross_dataset(native, cross):
    datasets = sorted({k[0] for k in native})
    archs = sorted({k[4] for k in native})
    out = []
    for dataset in datasets:
        for arch in archs:
            keys = [k for k in native if k[0] == dataset and k[4] == arch]
            held_outs = sorted({k[1] for k in keys})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for key in keys:
                    if key[1] != ho:
                        continue
                    n_cell = native.get(key)
                    c_cell = cross.get(key)
                    if n_cell is None or c_cell is None:
                        continue
                    a_in = cell_auroc(n_cell, "any_instrument_iou")
                    a_cross = cell_auroc(c_cell, "any_instrument_iou")
                    if a_in is None or a_cross is None:
                        continue
                    seq_diffs[ho].append(a_in - a_cross)
            if seq_diffs:
                out.append(paired_test(seq_diffs,
                    f"[any-instrument] {dataset} {arch}: AUROC(in-domain) - AUROC(cross-dataset)  [positive = shift hurts]"))
    return out


def gapfill_jobs_by_kind(kind):
    if not os.path.exists(GAPFILL_PATH):
        return None
    raw = json.load(open(GAPFILL_PATH))
    return [v for v in raw.values() if v.get("kind") == kind and "error" not in v]


def comparison_5_10_mcdropout(native):
    jobs = gapfill_jobs_by_kind("mcdropout")
    if jobs is None:
        return [{"comparison": "[any-instrument] <dataset>: AUROC(MC-Dropout mean conf) - AUROC(native single-pass)",
                  "status": "PENDING: gapfill_sensitivity_results.json not yet written"}], \
               [{"comparison": "[any-instrument] pooled (both datasets, YOLOv8s only): AUROC(MC-Dropout -variance as score) - 0.5",
                  "status": "PENDING: gapfill_sensitivity_results.json not yet written"}]
    by_dataset = defaultdict(list)
    for j in jobs:
        by_dataset[j["dataset"]].append(j)

    out5 = []
    for dataset, cells in sorted(by_dataset.items()):
        held_outs = sorted({c["held_out_sequence"] for c in cells})
        seq_diffs = defaultdict(list)
        for ho in held_outs:
            for c in cells:
                if c["held_out_sequence"] != ho:
                    continue
                native_cell = native.get((dataset, ho, c["seed"], 0.0, "yolov8s"))
                if native_cell is None:
                    continue
                native_auroc = cell_auroc(native_cell, "any_instrument_iou")
                recs = c["mc_dropout_clean"]
                mcd_confs = np.array([r["mc_dropout_confidence"] for r in recs])
                mcd_ious = np.array([r["any_instrument_iou"] for r in recs])
                mcd_auroc = M.error_detection_auroc(mcd_confs, mcd_ious)
                if native_auroc is None or mcd_auroc is None:
                    continue
                seq_diffs[ho].append(mcd_auroc - native_auroc)
        if seq_diffs:
            out5.append(paired_test(seq_diffs,
                f"[any-instrument] {dataset}: AUROC(MC-Dropout mean conf) - AUROC(native single-pass)"))

    seq_diffs10 = defaultdict(list)
    for dataset, cells in by_dataset.items():
        for c in cells:
            recs = c["mc_dropout_clean"]
            # mc_dropout_variance lives in the ORIGINAL (merged-box-era) result file, which is
            # IoU-convention-independent -- it's a pure confidence-variance quantity across the
            # 10 stochastic passes, re-paired here with the new any-instrument correctness label.
            orig = json.load(open(os.path.join(
                ROOT, "results", "mcdropout_batch0_opencas" if dataset == "opencas" else "mcdropout_batch1_endovis",
                f"result_mcdropout_{dataset}_{c['held_out_sequence']}_seed{c['seed']}_{c['arch']}.json")))
            orig_by_fname = {p["filename"]: p["mc_dropout_variance"] for p in orig["test_predictions"]}
            neg_vars = np.array([-orig_by_fname[r["filename"]] for r in recs if r["filename"] in orig_by_fname])
            ious = np.array([r["any_instrument_iou"] for r in recs if r["filename"] in orig_by_fname])
            auroc = M.error_detection_auroc(neg_vars, ious)
            if auroc is not None:
                seq_key = f"{dataset}:{c['held_out_sequence']}"
                seq_diffs10[seq_key].append(auroc - 0.5)
    out10 = []
    if seq_diffs10:
        out10.append(paired_test(seq_diffs10,
            "[any-instrument] pooled (both datasets, YOLOv8s only): AUROC(MC-Dropout -variance as score) - 0.5"))
    return out5, out10


def comparison_3_temperature(native):
    jobs = gapfill_jobs_by_kind("tempcal")
    if jobs is None:
        return [{"comparison": "[any-instrument] <dataset> <arch>: ECE(native) - ECE(temperature-scaled)",
                  "status": "PENDING: gapfill_sensitivity_results.json not yet written"}]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import uncertainty_methods as U
    by_key = {(j["dataset"], j["held_out_sequence"], j["seed"], j["label_smoothing_lambda"], j["arch"]): j
              for j in jobs}
    datasets = sorted({k[0] for k in native})
    archs = sorted({k[4] for k in native})
    out = []
    for dataset in datasets:
        for arch in archs:
            keys = [k for k in native if k[0] == dataset and k[4] == arch]
            held_outs = sorted({k[1] for k in keys})
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for key in keys:
                    if key[1] != ho:
                        continue
                    n_cell = native.get(key)
                    iv_job = by_key.get(key)
                    if n_cell is None or iv_job is None:
                        continue
                    iv_recs = iv_job["inner_val"]
                    iv_confs = np.array([r["confidence"] for r in iv_recs])
                    iv_ious = np.array([r["any_instrument_iou"] for r in iv_recs])
                    T = U.fit_temperature(iv_confs, iv_ious)
                    test_confs = np.array([p["confidence"] for p in n_cell["predictions"]])
                    test_ious = np.array([p["any_instrument_iou"] for p in n_cell["predictions"]])
                    temp_confs = U.apply_temperature(test_confs, T)
                    native_ece = M.detection_aware_ece(test_confs, test_ious)[0]
                    temp_ece = M.detection_aware_ece(temp_confs, test_ious)[0]
                    seq_diffs[ho].append(native_ece - temp_ece)
            if seq_diffs:
                out.append(paired_test(seq_diffs,
                    f"[any-instrument] {dataset} {arch}: ECE(native) - ECE(temperature-scaled)  [positive = calibration improved]"))
    return out


def comparison_7_perturbations_full(native):
    jobs = gapfill_jobs_by_kind("perturb")
    if jobs is None:
        return [{"comparison": "[any-instrument] <dataset> <type> sev3: AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]",
                  "status": "PENDING: gapfill_sensitivity_results.json not yet written"}]
    pert_types = sorted(next(iter(jobs))["perturbations"].keys())
    by_dataset = defaultdict(list)
    for j in jobs:
        by_dataset[j["dataset"]].append(j)
    out = []
    for dataset, cells in sorted(by_dataset.items()):
        held_outs = sorted({c["held_out_sequence"] for c in cells})
        for pert_name in pert_types:
            seq_diffs = defaultdict(list)
            for ho in held_outs:
                for c in cells:
                    if c["held_out_sequence"] != ho:
                        continue
                    n_cell = native.get((dataset, ho, c["seed"], c["label_smoothing_lambda"], c["arch"]))
                    if n_cell is None:
                        continue
                    orig_auroc = cell_auroc(n_cell, "any_instrument_iou")
                    recs = c["perturbations"][pert_name]
                    p_confs = np.array([r["confidence"] for r in recs])
                    p_ious = np.array([r["any_instrument_iou"] for r in recs])
                    pert_auroc = M.error_detection_auroc(p_confs, p_ious)
                    if orig_auroc is None or pert_auroc is None:
                        continue
                    seq_diffs[ho].append(orig_auroc - pert_auroc)
            if seq_diffs:
                out.append(paired_test(seq_diffs,
                    f"[any-instrument] {dataset} {pert_name} sev3 (both archs pooled): AUROC(original) - AUROC(perturbed)  [positive = perturbation hurts]"))
    return out


def comparison_8_9_tta(native):
    jobs = gapfill_jobs_by_kind("tta")
    if jobs is None:
        return [{"comparison": "[any-instrument] <dataset> <arch>: AUROC(TTA mean conf) - AUROC(native single-pass)",
                  "status": "PENDING: gapfill_sensitivity_results.json not yet written"}], \
               [{"comparison": "[any-instrument] pooled (both datasets, both archs): AUROC(TTA -variance as score) - 0.5",
                  "status": "PENDING: gapfill_sensitivity_results.json not yet written"}]
    by_dataset_arch = defaultdict(list)
    for j in jobs:
        by_dataset_arch[(j["dataset"], j["arch"])].append(j)

    out8 = []
    for (dataset, arch), cells in sorted(by_dataset_arch.items()):
        held_outs = sorted({c["held_out_sequence"] for c in cells})
        seq_diffs = defaultdict(list)
        for ho in held_outs:
            for c in cells:
                if c["held_out_sequence"] != ho:
                    continue
                n_cell = native.get((dataset, ho, c["seed"], c["label_smoothing_lambda"], arch))
                if n_cell is None:
                    continue
                native_auroc = cell_auroc(n_cell, "any_instrument_iou")
                tta_confs = np.array([r["tta_mean_confidence"] for r in c["tta"]])
                tta_ious = np.array([r["original_any_instrument_iou"] for r in c["tta"]])
                tta_auroc = M.error_detection_auroc(tta_confs, tta_ious)
                if native_auroc is None or tta_auroc is None:
                    continue
                seq_diffs[ho].append(tta_auroc - native_auroc)
        if seq_diffs:
            out8.append(paired_test(seq_diffs,
                f"[any-instrument] {dataset} {arch}: AUROC(TTA mean conf) - AUROC(native single-pass)"))

    seq_diffs9 = defaultdict(list)
    for (dataset, arch), cells in by_dataset_arch.items():
        for c in cells:
            variances = np.array([r["tta_variance"] for r in c["tta"]])
            ious = np.array([r["original_any_instrument_iou"] for r in c["tta"]])
            auroc = M.error_detection_auroc(-variances, ious)
            if auroc is not None:
                seq_key = f"{dataset}:{c['held_out_sequence']}"
                seq_diffs9[seq_key].append(auroc - 0.5)
    out9 = []
    if seq_diffs9:
        out9.append(paired_test(seq_diffs9,
            "[any-instrument] pooled (both datasets, both archs): AUROC(TTA -variance as score) - 0.5"))
    return out8, out9


def holm_bonferroni(results, alpha=0.05):
    """results: list of dicts with 'wilcoxon_p' (float or None). Returns the same list with
    'wilcoxon_p_holm_adjusted' (the numeric Holm-adjusted p-value, same running-max formula as
    run_corrected_statistics.py's holm_bonferroni(), so both sides of the concordance table are
    computed identically and auditably) and 'sig' (the corrected-significant threshold label,
    or None, kept for backward compatibility with existing readers of this field)."""
    n = len(results)
    p_values = [r["wilcoxon_p"] if r.get("wilcoxon_p") is not None else 1.0 for r in results]
    indexed = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [None] * n
    running_max = 0.0
    for rank, orig_idx in enumerate(indexed):  # rank is 0-indexed, so k = rank+1
        k = rank + 1
        raw_adj = p_values[orig_idx] * (n - k + 1)
        running_max = max(running_max, raw_adj)
        adjusted[orig_idx] = min(running_max, 1.0)
    for i, r in enumerate(results):
        r["wilcoxon_p_holm_adjusted"] = adjusted[i]
        r["sig"] = "**" if adjusted[i] < alpha else None
    return results


def main():
    native, cross = load_native_cross()

    results = []
    results += comparison_1_label_smoothing(native)
    results += comparison_2_ensembling(native)
    temp_results = comparison_3_temperature(native)
    results += temp_results
    results += comparison_4_architecture(native)
    mcd5, mcd10 = comparison_5_10_mcdropout(native)
    results += mcd5
    results += comparison_6_cross_dataset(native, cross)
    results += comparison_7_perturbations_full(native)
    tta8, tta9 = comparison_8_9_tta(native)
    results += tta8
    results += tta9
    results += mcd10

    n_total = len(results)
    n_pending = sum(1 for r in results if "status" in r)
    n_computed = n_total - n_pending

    computed = [r for r in results if "status" not in r]
    pending = [r for r in results if "status" in r]

    out = {
        "n_comparisons_in_family": 46,
        "n_computed": n_computed,
        "n_pending": n_pending,
        "correction": ("Holm-Bonferroni across all 46 -- applied below" if n_computed == 46
                        else "PENDING: Holm-Bonferroni not applied -- full 46-comparison family "
                             "not yet available (correction must rank the complete family, not "
                             "a partial one)"),
    }
    if n_computed == 46:
        computed = holm_bonferroni(computed)
    out["results"] = computed
    out["pending"] = pending

    with open(OUTPUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Computed {n_computed}/46, pending {n_pending}/46. Wrote {OUTPUT_PATH}")
    for r in computed:
        print(f"  {r['comparison']}: mean_diff={r['mean_diff']:.4f} p={r['wilcoxon_p']}")
    for r in pending:
        print(f"  PENDING: {r['comparison']}")


if __name__ == "__main__":
    main()
