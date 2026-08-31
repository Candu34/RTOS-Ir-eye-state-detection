"""
prepare_inattention.py

Turns the DMD v6 Roboflow export into train/val .npy arrays for the STM32H750
inattention classifier.

Two things about this dataset drive every decision below, and both were measured
rather than assumed:

1. The shipped train/valid/test split leaks. All 30 source clips appear in all
   three splits, so a "validation" frame is typically an adjacent video frame to
   a training frame. The shipped split is discarded and replaced with a
   subject-level hold-out.

2. Frames are 640x360 (16:9) but the target camera is QQVGA 160x120 (4:3).
   Squashing 16:9 into a square would stretch every face by 1.33x relative to
   what the camera delivers, so frames are centre-cropped to 4:3 first.

Usage:
    python prepare_inattention.py                      # report + write .npy
    python prepare_inattention.py --report-only        # report, write nothing
    python prepare_inattention.py --val-subjects gA_1 gB_8
"""

import argparse
import collections
import itertools
import json
import os
import re
import sys

import numpy as np
from PIL import Image

# --- Dataset layout ---------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "inanttention_dataset")
SPLITS = ("train", "valid", "test")

# Model input geometry. 64x64 single channel is what fits the flash budget;
# see CLAUDE.md section 9.
IMG_SIZE = 64
TARGET_ASPECT = 4.0 / 3.0  # QQVGA 160x120, what the camera actually delivers

# Subject id is the leading group+number in the filename, e.g.
#   gB_8_s1_2019-03-11T15-01-33-01-00_ir_face_mp4-293_jpg.rf.<hash>.jpg
SUBJECT_RE = re.compile(r"^(g[A-Z]_\d+)")

# Everything before Roboflow's "_jpg.rf.<hash>" suffix identifies the source
# video frame. Two rows sharing this key are augmented copies of one frame.
AUG_SUFFIX = "_jpg.rf."


def source_frame_key(filename):
    """Identify the original video frame a (possibly augmented) image came from."""
    return filename.split(AUG_SUFFIX)[0]


def clip_key(filename):
    """Identify the source video: the frame key minus its trailing frame number."""
    return re.sub(r"-\d+$", "", source_frame_key(filename))


# --- Loading ----------------------------------------------------------------


def load_classes():
    path = os.path.join(DATASET, "train", "_classes.txt")
    with open(path) as fh:
        classes = fh.read().split()
    if not classes:
        sys.exit("error: %s is empty" % path)
    return classes


def load_records():
    """Read every annotation row from all three shipped splits into one list.

    Returns a list of dicts. Rows with no bounding box carry no label and are
    dropped -- there are 4 such rows in the shipped train split.
    """
    records = []
    unlabelled = 0

    for split in SPLITS:
        path = os.path.join(DATASET, split, "_annotations.txt")
        if not os.path.exists(path):
            sys.exit("error: missing %s -- is the dataset extracted?" % path)

        with open(path) as fh:
            for line in fh:
                parts = line.strip().split(" ")
                if not parts or not parts[0]:
                    continue
                filename, boxes = parts[0], parts[1:]
                if not boxes:
                    unlabelled += 1
                    continue

                subject = SUBJECT_RE.match(filename)
                if subject is None:
                    sys.exit("error: cannot parse subject from %r" % filename)

                # One box per image throughout this dataset; the class is the
                # 5th field. Take the first box's class as the frame label.
                label = int(boxes[0].split(",")[4])

                records.append(
                    {
                        "path": os.path.join(DATASET, split, filename),
                        "filename": filename,
                        "subject": subject.group(1),
                        "label": label,
                        "frame": source_frame_key(filename),
                        "clip": clip_key(filename),
                        "shipped_split": split,
                    }
                )

    return records, unlabelled


# --- Reporting --------------------------------------------------------------


def report(records, unlabelled, classes):
    """Print what is actually in the dataset. Computed, never hardcoded."""
    n = len(records)
    subjects = sorted({r["subject"] for r in records})
    clips = {r["clip"] for r in records}
    frames = {r["frame"] for r in records}

    print("=" * 72)
    print("DATASET REPORT")
    print("=" * 72)
    print("path                : %s" % DATASET)
    print("labelled images     : %d" % n)
    print("dropped (no box)    : %d" % unlabelled)
    print("distinct source frames : %d  (rest are Roboflow augmented copies)" % len(frames))
    print("distinct clips      : %d" % len(clips))
    print("subjects            : %d  %s" % (len(subjects), ", ".join(subjects)))

    # Image geometry, sampled -- decoding all 14k just to print this is wasteful.
    sizes = collections.Counter()
    modes = collections.Counter()
    grayscale = True
    for r in records[:: max(1, n // 40)]:
        with Image.open(r["path"]) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
            arr = np.asarray(im.convert("RGB")).astype(np.int16)
        if np.abs(arr[:, :, 0] - arr[:, :, 1]).max() > 2:
            grayscale = False
    print("image sizes (sample): %s" % dict(sizes))
    print("PIL modes   (sample): %s" % dict(modes))
    print("content             : %s" % ("true grayscale" if grayscale else "HAS COLOUR"))

    print("\nCLASS BALANCE")
    counts = collections.Counter(r["label"] for r in records)
    biggest = max(counts.values())
    smallest = min(counts.values())
    for idx in sorted(counts):
        share = 100.0 * counts[idx] / n
        print("  %-18s %6d  %5.1f%%" % (classes[idx], counts[idx], share))
    print("  imbalance ratio    %.1f:1  -> class weighting required" % (biggest / smallest))

    print("\nCLASS PRESENCE PER SUBJECT")
    per_subject = collections.defaultdict(collections.Counter)
    for r in records:
        per_subject[r["subject"]][r["label"]] += 1
    print("  %-8s%s%9s" % ("subject", "".join("%10s" % c[:9] for c in classes), "total"))
    for s in subjects:
        row = per_subject[s]
        print(
            "  %-8s%s%9d"
            % (s, "".join("%10d" % row[i] for i in range(len(classes))), sum(row.values()))
        )
    missing = {s: [classes[i] for i in range(len(classes)) if per_subject[s][i] == 0]
               for s in subjects}
    missing = {s: m for s, m in missing.items() if m}
    if missing:
        print("  WARNING: classes absent for some subjects: %s" % missing)
    else:
        print("  every class present for every subject -- subject split costs no class")

    print("\nWHY THE SHIPPED SPLIT IS DISCARDED")
    by_split = {s: {r["clip"] for r in records if r["shipped_split"] == s} for s in SPLITS}
    for s in ("valid", "test"):
        overlap = len(by_split["train"] & by_split[s])
        print(
            "  clips in both shipped train and %-5s : %d of %d"
            % (s, overlap, len(by_split[s]))
        )
    print("  -> validation frames are adjacent video frames to training frames.")
    print("     Real sample size is %d subjects / %d clips, not %d images."
          % (len(subjects), len(clips), n))
    print()


# --- Split ------------------------------------------------------------------


def choose_val_subjects(records, classes, lo=0.15, hi=0.25):
    """Pick the hold-out subjects whose class mix best matches the whole dataset.

    Deterministic: searches every 2- and 3-subject combination inside the size
    band and returns the one with the smallest L1 distance between its class
    distribution and the overall one. Ties break on the sorted subject tuple, so
    repeated runs give the same answer.
    """
    per_subject = collections.defaultdict(collections.Counter)
    for r in records:
        per_subject[r["subject"]][r["label"]] += 1

    subjects = sorted(per_subject)
    total = len(records)
    k = len(classes)
    overall = [sum(per_subject[s][i] for s in subjects) / total for i in range(k)]

    best = None
    for size in (2, 3):
        for combo in itertools.combinations(subjects, size):
            n = sum(sum(per_subject[s].values()) for s in combo)
            if not (lo * total <= n <= hi * total):
                continue
            dist = [sum(per_subject[s][i] for s in combo) / n for i in range(k)]
            l1 = sum(abs(a - b) for a, b in zip(dist, overall))
            key = (round(l1, 12), combo)
            if best is None or key < best[0]:
                best = (key, combo, n, l1)

    if best is None:
        sys.exit(
            "error: no 2- or 3-subject hold-out lands between %.0f%% and %.0f%% of the "
            "data; pass --val-subjects explicitly" % (100 * lo, 100 * hi)
        )

    _, combo, n, l1 = best
    print("SPLIT SELECTION")
    print("  held-out subjects : %s" % ", ".join(combo))
    print("  val size          : %d images (%.1f%% of %d)" % (n, 100.0 * n / total, total))
    print("  class-distribution L1 vs overall : %.4f" % l1)
    return list(combo)


def split_records(records, val_subjects):
    val_set = set(val_subjects)
    known = {r["subject"] for r in records}
    unknown = val_set - known
    if unknown:
        sys.exit("error: unknown subject(s) %s; available: %s"
                 % (sorted(unknown), sorted(known)))

    train = [r for r in records if r["subject"] not in val_set]
    val = [r for r in records if r["subject"] in val_set]

    # Roboflow triplicated training frames via horizontal flips. Keeping those
    # copies in validation would weight some frames 3x in the metrics, so keep
    # one image per source frame on the val side.
    seen = set()
    deduped = []
    for r in sorted(val, key=lambda r: r["filename"]):
        if r["frame"] in seen:
            continue
        seen.add(r["frame"])
        deduped.append(r)
    dropped = len(val) - len(deduped)
    if dropped:
        print("  val deduplicated  : %d -> %d images (removed %d augmented copies)"
              % (len(val), len(deduped), dropped))

    return train, deduped


# --- Preprocessing ----------------------------------------------------------


def preprocess(path):
    """640x360 IR frame -> 64x64x1 uint8, cropped to the camera's aspect ratio.

    Centre-crops to 4:3 before resizing. Without this the 16:9 frame would be
    squashed into a square, stretching faces 1.33x vertically relative to what
    the QQVGA camera delivers at inference time.
    """
    with Image.open(path) as im:
        im = im.convert("L")
        w, h = im.size

        target_w = int(round(h * TARGET_ASPECT))
        if target_w <= w:
            left = (w - target_w) // 2
            box = (left, 0, left + target_w, h)
        else:
            # Frame is narrower than 4:3; crop height instead.
            target_h = int(round(w / TARGET_ASPECT))
            top = (h - target_h) // 2
            box = (0, top, w, top + target_h)

        im = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR, box=box)
        return np.asarray(im, dtype=np.uint8)


def build_arrays(records, label):
    n = len(records)
    X = np.zeros((n, IMG_SIZE, IMG_SIZE, 1), dtype=np.uint8)
    y = np.zeros((n,), dtype=np.int32)

    for i, r in enumerate(records):
        X[i, :, :, 0] = preprocess(r["path"])
        y[i] = r["label"]
        if (i + 1) % 2000 == 0 or i + 1 == n:
            print("  %s: %d/%d" % (label, i + 1, n))

    return X, y


# --- Main -------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-subjects", nargs="+", default=None,
                    help="subjects to hold out, e.g. gA_2 gA_3 gB_9 "
                         "(default: chosen automatically for class balance)")
    ap.add_argument("--out-dir", default=HERE, help="where to write the .npy files")
    ap.add_argument("--report-only", action="store_true",
                    help="print the dataset report and exit without writing")
    args = ap.parse_args()

    classes = load_classes()
    records, unlabelled = load_records()
    if not records:
        sys.exit("error: no labelled rows found in %s" % DATASET)

    report(records, unlabelled, classes)

    if args.report_only:
        return

    val_subjects = args.val_subjects or choose_val_subjects(records, classes)
    train, val = split_records(records, val_subjects)

    if not train or not val:
        sys.exit("error: split left one side empty (train=%d val=%d)" % (len(train), len(val)))

    train_subjects = sorted({r["subject"] for r in train})
    val_subjects = sorted({r["subject"] for r in val})
    leak = set(train_subjects) & set(val_subjects)
    assert not leak, "subject leak between train and val: %s" % leak

    print("\nPREPROCESSING (%dx%d grayscale, centre-cropped to 4:3)" % (IMG_SIZE, IMG_SIZE))
    X_train, y_train = build_arrays(train, "train")
    X_val, y_val = build_arrays(val, "val")

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(args.out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(args.out_dir, "X_val.npy"), X_val)
    np.save(os.path.join(args.out_dir, "y_val.npy"), y_val)

    manifest = {
        "dataset": DATASET,
        "source": "DMD v6 (Roboflow export, universe.roboflow.com/driver-monitoring/dmd-tfiw0)",
        "classes": classes,
        "img_size": IMG_SIZE,
        "preprocessing": "grayscale -> centre-crop to 4:3 -> resize %d x %d -> uint8"
                         % (IMG_SIZE, IMG_SIZE),
        "shipped_split_discarded": True,
        "shipped_split_reason": "all source clips appear in all three shipped splits, so "
                                "validation frames are adjacent video frames to training "
                                "frames",
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "train_images": int(len(train)),
        "val_images": int(len(val)),
        "train_class_counts": {classes[i]: int((y_train == i).sum()) for i in range(len(classes))},
        "val_class_counts": {classes[i]: int((y_val == i).sum()) for i in range(len(classes))},
    }
    manifest_path = os.path.join(args.out_dir, "split_manifest.json")
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("\nWROTE")
    print("  X_train.npy  %s  %.1f MB" % (X_train.shape, X_train.nbytes / 1e6))
    print("  y_train.npy  %s" % (y_train.shape,))
    print("  X_val.npy    %s  %.1f MB" % (X_val.shape, X_val.nbytes / 1e6))
    print("  y_val.npy    %s" % (y_val.shape,))
    print("  %s" % manifest_path)
    print("\n  train subjects: %s" % ", ".join(train_subjects))
    print("  val subjects  : %s" % ", ".join(val_subjects))
    print("  train counts  : %s" % manifest["train_class_counts"])
    print("  val counts    : %s" % manifest["val_class_counts"])


if __name__ == "__main__":
    main()
