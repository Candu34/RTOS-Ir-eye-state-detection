import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from sklearn.cluster import AgglomerativeClustering

IMG_SIZE = 64
THUMB = 32
NATIVE = (640, 480)

GROUP_DISTANCE = 0.06
DEDUP_COSINE = 0.99
STD_FLOOR = 1.0
STD_SPAN = 6.0

SEED = 0
SEARCH_TRIALS = 4000


def list_dataset(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    items = []
    for c in classes:
        for f in sorted(os.listdir(os.path.join(root, c))):
            items.append((os.path.join(root, c, f), c))
    return classes, items


def standardize(gray):
    mean = gray.mean()
    std = max(gray.std(), STD_FLOOR)
    v = 128.0 + (gray - mean) * (255.0 / (STD_SPAN * std))
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def load_all(items):
    thumbs, inputs, paths, labels, native = [], [], [], [], []
    corrupt = []
    for path, label in items:
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                size = rgb.size
                gray = rgb.convert("L")
                thumb = np.asarray(gray.resize((THUMB, THUMB), Image.BILINEAR), np.float32)
                model_in = np.asarray(gray.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                                      np.float32)
        except Exception:
            corrupt.append(path)
            continue
        thumbs.append(((thumb - thumb.mean()) / (thumb.std() + 1e-6)).ravel())
        inputs.append(standardize(model_in))
        paths.append(path)
        labels.append(label)
        native.append(size == NATIVE)
    return (np.asarray(thumbs, np.float32), np.asarray(inputs, np.uint8),
            np.asarray(paths), np.asarray(labels), np.asarray(native), corrupt)


def normalise(mat):
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


def build_groups(thumbs):
    norm = normalise(thumbs)
    dist = np.clip(1.0 - norm @ norm.T, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=GROUP_DISTANCE,
                                    metric="precomputed", linkage="average")
    return model.fit_predict(dist), norm


def choose_val_groups(group_ids, labels, classes, val_frac):
    n_groups = int(group_ids.max()) + 1
    per_group = np.zeros((n_groups, len(classes)), np.int64)
    index = {c: i for i, c in enumerate(classes)}
    for g, lab in zip(group_ids, labels):
        per_group[g, index[lab]] += 1

    totals = per_group.sum(axis=0)
    target = totals / totals.sum()
    budget = val_frac * totals.sum()
    floor = (val_frac - 0.06) * totals.sum()

    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(SEARCH_TRIALS):
        chosen = np.zeros(n_groups, bool)
        running = np.zeros(len(classes), np.int64)
        for g in rng.permutation(n_groups):
            if running.sum() + per_group[g].sum() <= budget:
                chosen[g] = True
                running = running + per_group[g]
        if running.sum() < floor:
            continue
        l1 = float(np.abs(running / running.sum() - target).sum())
        if best is None or l1 < best[0]:
            best = (l1, chosen.copy())

    if best is None:
        raise RuntimeError("no group subset reached the requested validation fraction")
    l1, chosen = best
    val_groups = set(int(g) for g in np.where(chosen)[0])
    mask = np.array([g in val_groups for g in group_ids])
    return mask, val_groups, l1


def dedup(indices, norm):
    sub = norm[indices]
    parent = list(range(len(sub)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for start in range(0, len(sub), 1024):
        sim = sub[start:start + 1024] @ sub.T
        r, c = np.where(sim >= DEDUP_COSINE)
        r = r + start
        for a, b in zip(r, c):
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    seen, keep = set(), []
    for i in range(len(sub)):
        root = find(i)
        if root not in seen:
            seen.add(root)
            keep.append(indices[i])
    return np.asarray(keep, dtype=np.int64)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset",
                    default=os.path.join(here, "Multi-Class Driver Behavior Image Dataset"))
    ap.add_argument("--out", default=here)
    ap.add_argument("--val-frac", type=float, default=0.22)
    args = ap.parse_args()

    root = os.path.abspath(args.dataset)
    if not os.path.isdir(root):
        sys.exit("dataset folder not found: %s" % root)

    classes, items = list_dataset(root)
    thumbs, inputs, paths, labels, native, corrupt = load_all(items)

    t_idx = np.where(native)[0]
    p_idx = np.where(~native)[0]
    t_labels = labels[t_idx]

    group_ids, t_norm = build_groups(thumbs[t_idx])
    n_groups = int(group_ids.max()) + 1

    val_mask, val_groups, l1 = choose_val_groups(group_ids, t_labels, classes, args.val_frac)
    train_local = np.where(~val_mask)[0]
    val_local = dedup(np.where(val_mask)[0], t_norm)

    assert not (set(int(g) for g in group_ids[train_local]) & val_groups)

    index = {c: i for i, c in enumerate(classes)}
    X_train = inputs[t_idx[train_local]][..., None]
    y_train = np.array([index[c] for c in t_labels[train_local]], np.int32)
    X_val = inputs[t_idx[val_local]][..., None]
    y_val = np.array([index[c] for c in t_labels[val_local]], np.int32)
    X_probe = inputs[p_idx][..., None]
    y_probe = np.array([index[c] for c in labels[p_idx]], np.int32)

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    for name, arr in (("X_train", X_train), ("y_train", y_train),
                      ("X_val", X_val), ("y_val", y_val),
                      ("X_probe", X_probe), ("y_probe", y_probe)):
        np.save(os.path.join(out, name + ".npy"), arr)

    rel = lambda p: os.path.relpath(p, root).replace("\\", "/")
    manifest = {
        "dataset_root": root,
        "classes": classes,
        "lcd_labels": {c: c.split("_")[0].upper()[:12] for c in classes},
        "image_size": IMG_SIZE,
        "preprocessing": {
            "formula": "v = clip(round(128 + (g - mean) * 255 / (%.1f * max(std, %.1f))), 0, 255)"
                       % (STD_SPAN, STD_FLOOR),
            "std_floor": STD_FLOOR,
            "std_span": STD_SPAN,
            "int8_tensor": "int8 = v - 128   (scale 1.0, zero_point -128)",
        },
        "grouping": {
            "distance_threshold": GROUP_DISTANCE,
            "n_groups": n_groups,
        },
        "val_dedup_cosine": DEDUP_COSINE,
        "seed": SEED,
        "counts": {
            "train": {c: int((y_train == index[c]).sum()) for c in classes},
            "val": {c: int((y_val == index[c]).sum()) for c in classes},
            "probe": {c: int((y_probe == index[c]).sum()) for c in classes},
        },
        "val_class_distribution_l1": l1,
        "val_groups": sorted(val_groups),
        "val_files": sorted(rel(p) for p in paths[t_idx[val_local]]),
        "probe_files": sorted(rel(p) for p in paths[p_idx]),
        "corrupt_files_skipped": sorted(rel(p) for p in corrupt),
    }
    with open(os.path.join(out, "split_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("groups %d, held out %d (L1 %.4f)" % (n_groups, len(val_groups), l1))
    print("%-20s %8s %8s %8s" % ("class", "train", "val", "probe"))
    for c in classes:
        i = index[c]
        print("%-20s %8d %8d %8d" % (c, (y_train == i).sum(), (y_val == i).sum(),
                                     (y_probe == i).sum()))
    print("%-20s %8d %8d %8d" % ("total", len(y_train), len(y_val), len(y_probe)))


if __name__ == "__main__":
    main()
