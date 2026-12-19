"""Builds the flat task list the Kaggle re-inference job (run_instrument_sensitivity_kaggle.py)
consumes, so that script doesn't need any of the existing result JSONs uploaded -- just this
one small manifest. Two kinds of tasks per checkpoint:

- "native": re-run inference on the checkpoint's own held-out test images (same images
  already scored in the original result JSON's test_predictions) -- needed for items 1(c)/(d)
  and item 2's primary/label-smoothing/ensembling recomputation.
- "cross": for every checkpoint that has a gapfill cross-dataset entry, re-run inference on
  every image of the *other* dataset -- needed for item 2's cross-dataset-drop recomputation.

Output: study/results/inference_task_manifest.json
    [{"task_id": ..., "kind": "native"|"cross", "dataset": ..., "held_out_sequence": ...,
      "seed": ..., "label_smoothing_lambda": ..., "arch": ..., "checkpoint_filename": ...,
      "eval_dataset": ..., "images": [{"filename":..., "sequence":...}, ...]}, ...]
"""
import os
import csv
import glob
import json

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
RESULTS_DIR = os.path.join(HERE, "results")

MANIFESTS = {
    "opencas": os.path.join(HERE, "data", "manifest.csv"),
    "endovis": os.path.join(HERE, "data_endovis", "manifest.csv"),
}


def checkpoint_filename(dataset, held_out, seed, lam, arch):
    return f"{dataset}_{held_out}_seed{seed}_lam{lam}_{arch}.pt"


def main():
    full_manifests = {ds: list(csv.DictReader(open(p))) for ds, p in MANIFESTS.items()}

    tasks = []
    task_id = 0

    # --- native tasks: one per existing result_*.json cell ---
    all_result_paths = glob.glob(os.path.join(RESULTS_DIR, "*", "result_*.json"))
    native_paths = []
    for path in all_result_paths:
        d = json.load(open(path))
        if "test_predictions" not in d or "label_smoothing_lambda" not in d:
            continue  # excludes mcdropout cells (inner_val_predictions, no lambda, different
                      # checkpoint naming -- not part of the primary/label-smoothing/
                      # ensembling/cross-dataset grid this manifest is for)
        native_paths.append(path)
        ckpt_fn = checkpoint_filename(d["dataset"], d["held_out_sequence"], d["seed"],
                                        d["label_smoothing_lambda"], d["arch"])
        images = [{"filename": p["filename"], "sequence": p["sequence"]} for p in d["test_predictions"]]
        tasks.append({
            "task_id": task_id, "kind": "native",
            "dataset": d["dataset"], "held_out_sequence": d["held_out_sequence"],
            "seed": d["seed"], "label_smoothing_lambda": d["label_smoothing_lambda"],
            "arch": d["arch"], "checkpoint_filename": ckpt_fn,
            "eval_dataset": d["dataset"], "images": images,
        })
        task_id += 1

    # --- cross tasks: one per gapfill_*.json cell with a cross_dataset entry ---
    gapfill_paths = glob.glob(os.path.join(RESULTS_DIR, "*", "gapfill_*.json"))
    n_cross = 0
    for path in gapfill_paths:
        d = json.load(open(path))
        cross = d.get("cross_dataset")
        if not cross:
            continue
        other_dataset = cross["other_dataset"]
        ckpt_fn = checkpoint_filename(d["dataset"], d["held_out_sequence"], d["seed"],
                                        d["label_smoothing_lambda"], d["arch"])
        images = [{"filename": r["filename"], "sequence": r["sequence"]}
                  for r in full_manifests[other_dataset]]
        tasks.append({
            "task_id": task_id, "kind": "cross",
            "dataset": d["dataset"], "held_out_sequence": d["held_out_sequence"],
            "seed": d["seed"], "label_smoothing_lambda": d["label_smoothing_lambda"],
            "arch": d["arch"], "checkpoint_filename": ckpt_fn,
            "eval_dataset": other_dataset, "images": images,
        })
        task_id += 1
        n_cross += 1

    out_path = os.path.join(RESULTS_DIR, "inference_task_manifest.json")
    with open(out_path, "w") as f:
        json.dump(tasks, f)

    n_native = len(native_paths)
    total_images = sum(len(t["images"]) for t in tasks)
    print(f"Wrote {out_path}: {n_native} native tasks, {n_cross} cross tasks, "
          f"{total_images} total (checkpoint, image) inference pairs")


if __name__ == "__main__":
    main()
