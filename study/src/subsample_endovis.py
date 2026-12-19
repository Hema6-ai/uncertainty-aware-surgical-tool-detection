"""Subsample the fully-built EndoVis dataset (study/data_endovis, 1778 frames across 8
sequences after empty-mask filtering) down to match PREREG.md's original intent of ~75
frames/sequence -- the pre-reg assumed subsampling but build_dataset_endovis.py never
actually applied it, leaving a dataset ~13x bigger per fold than planned (~975 GPU-hours
for the full 160-run grid instead of the pre-registered ~87).

Deterministic stride-N subsampling per sequence (not random), so the exact same frames are
selected every time this is re-run -- no seed to record, no tunable choice made per-fold.
Sequences 9-10 (300 frames each in the official challenge) are not present in the Kaggle
mirror used here; PREREG.md is updated to state 8 sequences honestly rather than silently
keeping the original "10 sequences" claim.

Overwrites study/data_endovis/{images,labels,manifest.csv} in place and regenerates
study/results/splits_endovis.json. Re-run build_dataset_endovis.py first if the full
(unsampled) dataset is ever needed again -- it rebuilds from the original source bmps.
"""
import os, csv, json, shutil

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study/
DATA_DIR = os.path.join(HERE, "data_endovis")
RESULTS_DIR = os.path.join(HERE, "results")
TARGET_PER_SEQ = 75
STRIDE = 3  # 225/3 = 75, matches pre-reg's target exactly for full-length sequences


def build():
    manifest_path = os.path.join(DATA_DIR, "manifest.csv")
    rows = list(csv.DictReader(open(manifest_path)))

    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r["filename"])
    for seq in by_seq:
        by_seq[seq].sort()  # filenames are seq_N_frameFFF.png, lexicographic == frame order

    keep = set()
    for seq, files in by_seq.items():
        subsampled = files[::STRIDE]
        for f in subsampled:
            keep.add((seq, f))
        print(f"{seq}: {len(files)} -> {len(subsampled)} frames (stride={STRIDE})")

    new_manifest = [r for r in rows if (r["sequence"], r["filename"]) in keep]

    # delete files NOT kept, from both images/ and labels/
    removed = 0
    for seq, files in by_seq.items():
        for f in files:
            if (seq, f) not in keep:
                img_p = os.path.join(DATA_DIR, "images", seq, f)
                lbl_p = os.path.join(DATA_DIR, "labels", seq, f.replace(".png", ".txt"))
                if os.path.isfile(img_p):
                    os.remove(img_p)
                    removed += 1
                if os.path.isfile(lbl_p):
                    os.remove(lbl_p)

    with open(manifest_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "sequence"])
        w.writeheader()
        w.writerows(new_manifest)

    print(f"\nRemoved {removed} image files (and matching labels).")
    print(f"New manifest: {len(new_manifest)} frames across {len(by_seq)} sequences.")

    sequences = sorted(by_seq.keys(), key=lambda s: int(s.split("_")[1]))
    folds = []
    for held_out in sequences:
        train_seqs = [s for s in sequences if s != held_out]
        fold = {
            "held_out_sequence": held_out,
            "train_sequences": train_seqs,
            "n_train_images": sum(1 for m in new_manifest if m["sequence"] in train_seqs),
            "n_val_images": sum(1 for m in new_manifest if m["sequence"] == held_out),
        }
        folds.append(fold)
        print(f"Fold (held-out={held_out}): train={fold['n_train_images']}, val={fold['n_val_images']}")

    with open(os.path.join(RESULTS_DIR, "splits_endovis.json"), "w") as f:
        json.dump({
            "sequences": sequences,
            "loso_folds": folds,
            "total_images": len(new_manifest),
            "subsampling": f"deterministic stride={STRIDE} per sequence, applied to the "
                            f"already-empty-mask-filtered full build (1778 frames/8 seqs)",
        }, f, indent=2)

    return new_manifest, folds


if __name__ == "__main__":
    build()
