"""
Dataset sanity check - run BEFORE any training.

Supports two layouts:
  * Roboflow export  - splits containing _annotations.txt / _classes.txt
                       (labels are `filename x1,y1,x2,y2,class_id`)
  * folder-per-class - <split>/<ClassName>/*.jpg

It answers the questions that decide whether a dataset is usable, and that
have already cost this project two models:

  1. SUBJECT LEAKAGE. If the same person appears in train and test, the
     score measures "can it recognise these people again", not "will it
     work on a new driver". CLAUDE.md section 11 applied a subject-level
     split to MRL for exactly this reason.

  2. Are the images video frames? Then labels are usually clip-level, the
     YawDD trap of section 12 (~85% of positive labels wrong there). Two
     independent signals are used: a `_mp4-<n>` filename marker (definitive)
     and an adjacent-vs-random similarity ratio (statistical, and only
     meaningful when filenames preserve capture order - Roboflow's content
     hashes destroy that ordering, so the filename signal is the reliable
     one).

  3. Augmentation duplicates. Copies of one source frame must never span
     train and validation.

  4. Geometry, so the firmware preprocessing spec can be confirmed.

  5. Contact sheets per class, for eyeball review. No script can confirm a
     label matches its frame, and that is the check that matters most.

Needs only numpy + Pillow (no TensorFlow).

Usage:
    python check_dataset.py --download          # fetch from Kaggle, then check
    python check_dataset.py <dataset_root>      # check an existing copy
"""

import argparse
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp"}
DATASET_SLUG = "zeyad1mashhour/driver-inattention-detection-dataset"

# Frame extracted from video, e.g. "..._mp4-403_jpg.rf.<hash>.jpg".
VIDEO_FRAME_RE = re.compile(r"_mp4-(\d+)", re.I)
# DMD identity: group + subject, e.g. "gA_5_s2_..." -> "gA_5".
SUBJECT_RE = re.compile(r"^(g[A-Za-z]_\d+)_")
# Strip Roboflow's augmentation hash to recover the source frame.
SOURCE_FRAME_RE = re.compile(r"^(.*?)_jpg\.rf\.[0-9a-f]+", re.I)

# Adjacent-vs-random similarity below this means adjacent frames are far more
# alike than chance. Only meaningful when filename order tracks capture order.
ADJACENT_RATIO_THRESHOLD = 0.5
PROBE_SIZE = (64, 36)


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------

def credentials_help():
    print("""
Kaggle API credentials are missing or rejected.

  1. Open  https://www.kaggle.com/settings/account
  2. Under "API", click "Create New Token" -> downloads kaggle.json
  3. Move it to:   %USERPROFILE%\\.kaggle\\kaggle.json
     (or set the KAGGLE_USERNAME and KAGGLE_KEY environment variables)
  4. Open the dataset page once and accept its rules if prompted:
     https://www.kaggle.com/datasets/""" + DATASET_SLUG + """

Then re-run with --download.
""")


def kaggle_download(dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", DATASET_SLUG,
           "-p", str(dest), "--unzip"]
    print(f"$ {' '.join(cmd)}\n(this is ~14k images, it will take a while)\n")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        print("kaggle CLI not found on PATH.  Install with:  pip install kaggle")
        return False

    output = (proc.stdout or "") + (proc.stderr or "")
    if output.strip():
        print(output.strip())
    if proc.returncode != 0:
        low = output.lower()
        if any(t in low for t in ("authenticat", "401", "403", "credential",
                                  "kaggle.json", "forbidden")):
            credentials_help()
        return False
    return True


# --------------------------------------------------------------------------
# layout discovery
# --------------------------------------------------------------------------

def has_images(d: Path) -> bool:
    try:
        return any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir() if f.is_file())
    except OSError:
        return False


def list_images(d: Path):
    return sorted(p for p in d.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def find_roboflow_splits(root: Path, max_depth=4):
    """Directories containing _annotations.txt, keyed by directory name."""
    out = {}

    def walk(d: Path, depth):
        if depth > max_depth:
            return
        if (d / "_annotations.txt").is_file():
            out[d.name] = d
        try:
            for s in d.iterdir():
                if s.is_dir():
                    walk(s, depth + 1)
        except OSError:
            pass

    walk(root, 0)
    # train first, then valid/val, then test, then anything else.
    order = {"train": 0, "valid": 1, "val": 1, "test": 2}
    return dict(sorted(out.items(), key=lambda kv: (order.get(kv[0], 3), kv[0])))


def read_classes(split_dir: Path):
    f = split_dir / "_classes.txt"
    if f.is_file():
        return [c.strip() for c in f.read_text().split() if c.strip()]
    return []


def parse_annotations(split_dir: Path):
    """-> list of (filename, class_id, (x1,y1,x2,y2) or None)"""
    rows = []
    for line in (split_dir / "_annotations.txt").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        name = parts[0]
        cid, box = None, None
        if len(parts) > 1:
            nums = parts[1].split(",")
            try:
                cid = int(nums[-1])
                if len(nums) >= 5:
                    box = tuple(int(v) for v in nums[:4])
            except ValueError:
                cid = None
        rows.append((name, cid, box))
    return rows


def find_class_roots(start: Path, max_depth=4):
    """Fallback: directories whose subdirectories are class folders."""
    found = []

    def walk(d: Path, depth):
        if depth > max_depth:
            return
        try:
            subs = [s for s in d.iterdir() if s.is_dir()]
        except OSError:
            return
        image_subs = [s for s in subs if has_images(s)]
        if len(image_subs) >= 2:
            found.append((d, len(image_subs),
                          sum(len(list_images(s)) for s in image_subs)))
        for s in subs:
            walk(s, depth + 1)

    walk(start, 0)
    found.sort(key=lambda t: (-t[1], -t[2]))
    return [d for d, _, _ in found]


def list_classes(root: Path):
    return sorted(d for d in root.iterdir() if d.is_dir() and has_images(d))


# --------------------------------------------------------------------------
# identity helpers
# --------------------------------------------------------------------------

def subject_of(name: str):
    m = SUBJECT_RE.match(name)
    return m.group(1) if m else None


def source_frame_of(name: str):
    """Filename with the augmentation hash stripped, so copies collapse."""
    m = SOURCE_FRAME_RE.match(name)
    return m.group(1) if m else name


def is_video_frame(name: str) -> bool:
    return VIDEO_FRAME_RE.search(name) is not None


# --------------------------------------------------------------------------
# image analyses
# --------------------------------------------------------------------------

def probe(path: Path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(PROBE_SIZE), dtype=np.int16)


def survey_geometry(paths, sample_n=200):
    sizes = Counter()
    for p in random.sample(list(paths), min(sample_n, len(paths))):
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1
        except Exception:                                  # noqa: BLE001
            pass
    return sizes


def video_signature(paths, sample_n=120):
    """
    Adjacent-pair similarity vs RANDOM-pair similarity.

    A fixed gap was used previously and aliased against period-2 structure
    (an even gap always compares same-phase images), which inverted the
    ratio. Random pairs have no such phase relationship.

    Only meaningful if filename order tracks capture order.
    Returns (adjacent_mad, random_mad, ratio) or (None, None, None).
    """
    paths = list(paths)
    if len(paths) < 8:
        return None, None, None

    span = min(sample_n, len(paths))
    start = random.randint(0, len(paths) - span) if len(paths) > span else 0
    window = paths[start:start + span]

    cache = {}

    def get(i):
        if i not in cache:
            try:
                cache[i] = probe(window[i])
            except Exception:                              # noqa: BLE001
                cache[i] = None
        return cache[i]

    def mad(i, j):
        a, b = get(i), get(j)
        return None if a is None or b is None else float(np.mean(np.abs(a - b)))

    adjacent = [m for m in (mad(i, i + 1) for i in range(len(window) - 1))
                if m is not None]

    randoms = []
    for _ in range(len(window) * 2):
        i, j = random.randrange(len(window)), random.randrange(len(window))
        if abs(i - j) > 2:
            m = mad(i, j)
            if m is not None:
                randoms.append(m)

    if not adjacent or not randoms:
        return None, None, None

    a_med, r_med = float(np.median(adjacent)), float(np.median(randoms))
    return a_med, r_med, (a_med / r_med if r_med > 1e-6 else 1.0)


def contact_sheet(paths, out_path: Path, n=36, cols=6, cell=160):
    picks = random.sample(list(paths), min(n, len(paths)))
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("L", (cols * cell, max(rows, 1) * cell), color=32)
    for i, p in enumerate(picks):
        try:
            with Image.open(p) as im:
                sheet.paste(im.convert("L").resize((cell, cell)),
                            ((i % cols) * cell, (i // cols) * cell))
        except Exception:                                  # noqa: BLE001
            continue
    sheet.save(out_path)
    return len(picks)


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------

def report_roboflow(splits, out_dir: Path, samples: int):
    print("layout       : Roboflow export (_annotations.txt)")

    classes = []
    for d in splits.values():
        classes = read_classes(d) or classes
    print(f"classes      : {len(classes)}  {', '.join(classes) if classes else '?'}")
    print(f"splits       : {', '.join(splits)}\n")

    data = {}
    for name, d in splits.items():
        rows = parse_annotations(d)
        files = [r[0] for r in rows]
        data[name] = dict(
            dir=d, rows=rows,
            subjects={s for f in files if (s := subject_of(f))},
            sources={source_frame_of(f) for f in files},
            n_video=sum(1 for f in files if is_video_frame(f)),
            labels=[r[1] for r in rows if r[1] is not None],
        )

    hdr = f"{'split':<8}{'rows':>8}{'sources':>10}{'aug':>7}{'subjects':>10}{'video':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, d in data.items():
        aug = len(d["rows"]) / max(len(d["sources"]), 1)
        vid = 100.0 * d["n_video"] / max(len(d["rows"]), 1)
        print(f"{name:<8}{len(d['rows']):>8}{len(d['sources']):>10}"
              f"{aug:>6.2f}x{len(d['subjects']):>10}{vid:>7.0f}%")
    print("-" * len(hdr))

    # ---- class distribution ----
    if classes:
        print(f"\n{'class':<20}" + "".join(f"{s:>10}" for s in data))
        for i, c in enumerate(classes):
            line = f"{c:<20}"
            for d in data.values():
                line += f"{sum(1 for x in d['labels'] if x == i):>10}"
            print(line)

    # ---- leakage ----
    names = list(data)
    print("\n--- SUBJECT leakage ---")
    any_subject_leak = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = data[a]["subjects"] & data[b]["subjects"]
            if ov:
                any_subject_leak = True
            print(f"  {a:<6} n {b:<6}: {len(ov):>3} shared   "
                  f"{'LEAK' if ov else 'clean'}")

    print("\n--- SOURCE-FRAME leakage (augmented copies) ---")
    any_source_leak = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = data[a]["sources"] & data[b]["sources"]
            if ov:
                any_source_leak = True
            print(f"  {a:<6} n {b:<6}: {len(ov):>5} shared   "
                  f"{'LEAK' if ov else 'clean'}")

    # ---- geometry ----
    train = data.get("train") or next(iter(data.values()))
    sample_paths = [train["dir"] / r[0] for r in train["rows"][:400]]
    sample_paths = [p for p in sample_paths if p.exists()]
    sizes = survey_geometry(sample_paths)
    report_geometry(sizes)

    # ---- face box sizes ----
    boxes = [r[2] for r in train["rows"] if r[2]]
    if boxes and sizes:
        iw = max(sizes, key=sizes.get)[0]
        w = np.array([b[2] - b[0] for b in boxes])
        frac = float(np.median(w)) / iw
        print(f"\nannotated box width: median {np.median(w):.0f} px "
              f"= {frac * 100:.0f}% of frame")
        print("effective size at the network input (squash full frame):")
        for inp in (64, 96, 128):
            print(f"    {inp}x{inp} -> {frac * inp:.0f} px")

    # ---- contact sheets, per class ----
    out_dir.mkdir(parents=True, exist_ok=True)
    by_class = defaultdict(list)
    for d in data.values():
        for name_, cid, _ in d["rows"]:
            if cid is not None:
                by_class[cid].append(d["dir"] / name_)
    for cid, paths in sorted(by_class.items()):
        label = classes[cid] if cid < len(classes) else f"class{cid}"
        contact_sheet([p for p in paths if p.exists()],
                      out_dir / f"{label}.png", n=samples)

    # ---- verdict ----
    video_pct = 100.0 * sum(d["n_video"] for d in data.values()) / \
        max(sum(len(d["rows"]) for d in data.values()), 1)
    verdict(any_subject_leak, any_source_leak, video_pct, out_dir)


def report_geometry(sizes: Counter):
    if not sizes:
        return
    print("\nresolutions (most common):")
    for (w, h), n in sizes.most_common(5):
        print(f"    {w}x{h}   aspect {w / h:.2f}   n={n}")
    (w, h), _ = sizes.most_common(1)[0]
    aspect = w / h
    print()
    if abs(aspect - 16 / 9) < 0.08:
        print("  -> 16:9. Firmware spec holds: crop 160x90 from the 160x120")
        print("     frame, then rescale to the network input.")
    elif abs(aspect - 4 / 3) < 0.08:
        print("  -> 4:3, NOT 16:9. Use the full 160x120 frame instead of a")
        print("     160x90 crop, or the geometry will not match.")
    else:
        print(f"  -> aspect {aspect:.2f} is neither 16:9 nor 4:3; recompute the")
        print("     crop so camera and dataset share geometry.")


def verdict(subject_leak, source_leak, video_pct, out_dir: Path):
    print("\n" + "=" * 64)
    if video_pct > 50:
        print(f"VIDEO FRAMES: {video_pct:.0f}% of filenames carry an _mp4-<n> marker.")
        print("Labels are therefore probably clip-level (CLAUDE.md section 12,")
        print("the YawDD trap). Never split randomly by frame.")
    if source_leak:
        print("\nCRITICAL: augmented copies of the same source frame span splits.")
        print("Validation scores will be inflated. De-duplicate by source frame.")
    if subject_leak:
        print("\nCRITICAL: the same subjects appear in multiple splits.")
        print("The provided split measures recognition of these people, not")
        print("generalisation to a new driver. REBUILD THE SPLIT BY SUBJECT,")
        print("holding out whole people - see CLAUDE.md section 11.")
    if not (subject_leak or source_leak or video_pct > 50):
        print("No leakage or video-frame signature detected.")

    print(f"\nContact sheets -> {out_dir.resolve()}")
    print("Open them and confirm each label matches its frame. No script can")
    print("do this part, and it is the check that matters most.")
    print("=" * 64)


def report_folders(root: Path, out_dir: Path, samples: int):
    classes = list_classes(root)
    print("layout       : folder-per-class")
    print(f"root         : {root}")
    print(f"classes      : {len(classes)}\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = f"{'class':<24}{'images':>8}{'adjacent':>10}{'random':>10}{'ratio':>8}  verdict"
    print(hdr)
    print("-" * len(hdr))

    sizes, total, video_like, all_names = Counter(), 0, [], []
    for cls in classes:
        paths = list_images(cls)
        total += len(paths)
        all_names += [p.name for p in paths]
        sizes.update(survey_geometry(paths))
        a, r, ratio = video_signature(paths)
        if ratio is None:
            print(f"{cls.name:<24}{len(paths):>8}{'-':>10}{'-':>10}{'-':>8}  too few")
        else:
            vid = ratio < ADJACENT_RATIO_THRESHOLD
            print(f"{cls.name:<24}{len(paths):>8}{a:>10.1f}{r:>10.1f}"
                  f"{ratio:>8.2f}  {'VIDEO FRAMES' if vid else 'independent'}")
            if vid:
                video_like.append(cls.name)
        contact_sheet(paths, out_dir / f"{cls.name.replace(' ', '_')}.png", n=samples)

    print("-" * len(hdr))
    print(f"{'TOTAL':<24}{total:>8}")
    report_geometry(sizes)

    subs = {s for n in all_names if (s := subject_of(n))}
    if subs:
        print(f"\nsubject ids recoverable from filenames: {len(subs)}")
        print("-> split by subject, not randomly.")

    video_pct = 100.0 * sum(1 for n in all_names if is_video_frame(n)) / max(len(all_names), 1)
    verdict(False, False, max(video_pct, 100.0 if video_like else 0.0), out_dir)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, nargs="?",
                    help="dataset directory (omit when using --download)")
    ap.add_argument("--download", action="store_true",
                    help="fetch the dataset from Kaggle first")
    ap.add_argument("--data-dir", type=Path, default=Path("data"),
                    help="where --download puts the dataset (default: ./data)")
    ap.add_argument("--out", type=Path, default=Path("dataset_report"))
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)

    if args.download:
        if args.data_dir.is_dir() and (find_roboflow_splits(args.data_dir)
                                       or find_class_roots(args.data_dir)):
            print(f"dataset already present in {args.data_dir}, skipping download")
        elif not kaggle_download(args.data_dir):
            raise SystemExit("download failed - see above")
        search_from = args.data_dir
    elif args.root is not None:
        search_from = args.root
    else:
        ap.error("give a dataset directory, or use --download")

    if not search_from.is_dir():
        raise SystemExit(f"not a directory: {search_from}")

    print(f"\ndataset root : {search_from}")

    splits = find_roboflow_splits(search_from)
    if splits:
        report_roboflow(splits, args.out, args.samples)
        return

    roots = ([search_from] if list_classes(search_from)
             else find_class_roots(search_from))
    if not roots:
        raise SystemExit(
            f"no recognisable dataset under {search_from}\n"
            "expected either _annotations.txt (Roboflow) or per-class folders")
    if len(roots) > 1:
        print("candidate splits:")
        for r in roots:
            print(f"    {r}  ({len(list_classes(r))} classes)")
        print(f"using: {roots[0]}\n")
    report_folders(roots[0], args.out, args.samples)


if __name__ == "__main__":
    main()
