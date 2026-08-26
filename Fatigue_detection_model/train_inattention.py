"""
Train the driver-inattention model for the STM32H750 target.

Binary: SafeDriving -> attentive (0), everything else -> inattentive (1).

Three things here exist because of specific failures already recorded in
CLAUDE.md, and should not be "simplified" away:

  * SUBJECT-LEVEL SPLIT. The dataset ships with all 10 subjects present in
    every split, so its own train/valid/test measures recognition of those
    people rather than generalisation to a new driver. Whole subjects are
    held out here instead (section 11 applied the same discipline to MRL).

  * SOURCE-FRAME DE-DUPLICATION. Roboflow augments train ~1.75x with
    horizontal flips. Copies of one source frame must never span the
    train/validation boundary.

  * PREPROCESSING THAT MATCHES THE FIRMWARE EXACTLY. The eye model failed
    on-device because what it was fed did not resemble what it was trained
    on. See preprocess() for the contract.

Budget for the target (measured, see the plan file):
    weights <= 55,792 B      MACC <= ~13 M      .text headroom 13,752 B

Requires TensorFlow:
    pip install tensorflow

Usage:
    python train_inattention.py dataset
    python train_inattention.py dataset --input-size 128 --epochs 40
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_dataset import (                                   # noqa: E402
    find_roboflow_splits, parse_annotations, read_classes,
    source_frame_of, subject_of,
)

ATTENTIVE_CLASS = "SafeDriving"

# Held out by default, chosen to span both recording groups so the score is
# not just "does it transfer within one setup".
DEFAULT_VAL_SUBJECTS = ["gA_4", "gB_9"]
DEFAULT_TEST_SUBJECTS = ["gA_5", "gB_10"]


# --------------------------------------------------------------------------
# preprocessing - must match Core/Src/EyeInfer.c
# --------------------------------------------------------------------------

def face_window(box, margin, jitter, rng, scale_jitter=0.0):
    """
    Square window around the annotated face box, expanded by `margin`.

    jitter/scale_jitter exist to train for the DEPLOYMENT condition, not to
    pad the training set. On-device there is no face detector, so the crop
    will be a fixed region that is only approximately right. A model trained
    on perfectly-centred crops collapses to chance when the crop is 20% off
    (measured), so the training distribution must cover that error envelope.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * margin
    if scale_jitter:
        side *= rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)
    if jitter:
        cx += rng.uniform(-jitter, jitter) * side
        cy += rng.uniform(-jitter, jitter) * side
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def preprocess(path: Path, size: int, box=None, margin=1.8,
               jitter=0.0, rng=None, scale_jitter=0.0) -> np.ndarray:
    """
    Greyscale, size x size, uint8 0..255.

    crop=full (box=None): squash the whole frame to a square. The firmware
    takes a 160x90 crop from the camera's 160x120 frame and rescales it, and
    the dataset is 640x360 - both 16:9, so squashing each applies the same
    geometric distortion and the sources stay comparable.

    crop=face (box given): crop a square window around the annotated face,
    expanded by `margin`. This removes the car interior, window and lighting
    that are constant per subject - the shortcut a whole-frame model latches
    onto - and raises the face from ~20% of the input to most of it.

    BOX resampling (area averaging) is deliberate: it is what a lower
    resolution sensor physically does, so it emulates the camera far better
    than nearest-neighbour, which would alias badly at a ~6.7x downscale.
    """
    with Image.open(path) as im:
        g = im.convert("L")
        if box is not None:
            g = g.crop(tuple(int(round(v)) for v in
                             face_window(box, margin, jitter, rng, scale_jitter)))
        g = g.resize((size, size), Image.BOX)
    return np.asarray(g, dtype=np.uint8)


def load_split(items, size, desc, use_face, margin=1.8, jitter=0.0, seed=0,
               scale_jitter=0.0):
    """items: list of record dicts. -> (uint8 images, int labels)"""
    rng = np.random.default_rng(seed)
    xs = np.zeros((len(items), size, size), dtype=np.uint8)
    ys = np.zeros(len(items), dtype=np.int32)
    missing_box = 0
    for i, it in enumerate(items):
        if i % 500 == 0:
            print(f"  {desc}: {i}/{len(items)}", end="\r", flush=True)
        box = it.get("box") if use_face else None
        if use_face and box is None:
            missing_box += 1
        try:
            xs[i] = preprocess(it["path"], size, box, margin, jitter, rng,
                               scale_jitter)
        except Exception as exc:                              # noqa: BLE001
            print(f"\n  ! unreadable {it['path'].name}: {exc}")
        ys[i] = it["label"]
    note = f"  ({missing_box} without a box, used full frame)" if missing_box else ""
    print(f"  {desc}: {len(items)} loaded{note}          ")
    return xs, ys


# --------------------------------------------------------------------------
# dataset assembly
# --------------------------------------------------------------------------

def gather(root: Path):
    """Pool every split, then re-split ourselves. -> list of dicts."""
    splits = find_roboflow_splits(root)
    if not splits:
        raise SystemExit(f"no Roboflow _annotations.txt found under {root}")

    classes = []
    for d in splits.values():
        classes = read_classes(d) or classes
    if ATTENTIVE_CLASS not in classes:
        raise SystemExit(f"class {ATTENTIVE_CLASS!r} not in {classes}")
    attentive_id = classes.index(ATTENTIVE_CLASS)

    items = []
    for d in splits.values():
        for name, cid, box in parse_annotations(d):
            if cid is None:
                continue
            p = d / name
            if not p.exists():
                continue
            items.append(dict(
                path=p,
                cls=cid,
                box=box,
                label=0 if cid == attentive_id else 1,
                subject=subject_of(name),
                source=source_frame_of(name),
            ))
    return items, classes, attentive_id


def dedup_by_source(items):
    """One record per source frame - drops Roboflow's augmented copies."""
    seen, out = set(), []
    for it in items:
        if it["source"] not in seen:
            seen.add(it["source"])
            out.append(it)
    return out


def split_by_subject(items, val_subs, test_subs):
    val_subs, test_subs = set(val_subs), set(test_subs)
    train = [i for i in items if i["subject"] not in val_subs | test_subs]
    val = [i for i in items if i["subject"] in val_subs]
    test = [i for i in items if i["subject"] in test_subs]
    return train, val, test


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

def build_model(size, tf):
    """
    Same family as the model already proven to fit and run on this target:
    4x (Conv/BN/ReLU/MaxPool) 8-16-32-32 -> Dense(16) -> sigmoid.

    Deliberately a single sigmoid rather than a 6-way softmax: .text has only
    13,752 B before the 64K alignment cliff, and each new X-CUBE-AI layer
    type pulls another runtime kernel into it.
    """
    from tensorflow.keras import layers, models

    inp = layers.Input((size, size, 1))
    x = inp
    for ch in (8, 16, 32, 32):
        x = layers.Conv2D(ch, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid", name="inattentive")(x)
    return models.Model(inp, out)


def export_int8(model, rep_images, out_path: Path, tf):
    """
    int8 TFLite. The input contract the firmware relies on is
    QLinear(1/255, -128), i.e. q = gray - 128, which follows from training
    on gray/255 in [0,1].
    """
    def rep_gen():
        for img in rep_images:
            yield [img.reshape(1, *img.shape, 1).astype(np.float32) / 255.0]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob = conv.convert()
    out_path.write_bytes(blob)
    return blob


def report_quantization(blob, tf):
    """Print the exported model's real quant params so the contract is checked."""
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    i_scale, i_zp = inp["quantization"]
    o_scale, o_zp = out["quantization"]
    print(f"\n  input : {inp['dtype'].__name__} {tuple(inp['shape'])} "
          f"QLinear({i_scale:.9f}, {i_zp})")
    print(f"  output: {out['dtype'].__name__} {tuple(out['shape'])} "
          f"QLinear({o_scale:.9f}, {o_zp})")

    ok = abs(i_scale - 1 / 255) < 1e-6 and i_zp == -128
    if ok:
        print("  -> matches the firmware contract  q = gray - 128")
    else:
        print("  -> WARNING: differs from q = gray - 128.")
        print("     Update rgb565_to_int8() in Core/Src/EyeInfer.c to match,")
        print("     or the model will be fed the wrong range on-device.")
    return o_scale, o_zp


# --------------------------------------------------------------------------

def evaluate(model, x, y, meta, classes, name, quiet=False):
    """
    Reports BALANCED accuracy as the headline number.

    Plain accuracy is misleading here: the held-out test subjects are ~71%
    inattentive, so a model that always answers "inattentive" scores 0.71
    while being useless. Balanced accuracy averages the two recalls, so that
    degenerate model scores 0.50 as it should.
    """
    probs = model.predict(x[..., None].astype("float32") / 255.0,
                          verbose=0).ravel()
    pred = (probs >= 0.5).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    rec_pos = tp / max(tp + fn, 1)          # recall on inattentive
    rec_neg = tn / max(tn + fp, 1)          # recall on attentive (specificity)
    balanced = (rec_pos + rec_neg) / 2
    m = dict(acc=(tp + tn) / max(len(y), 1), balanced=balanced,
             rec_pos=rec_pos, rec_neg=rec_neg,
             prec=tp / max(tp + fp, 1), tp=tp, fp=fp, tn=tn, fn=fn)
    if quiet:
        return m

    print(f"\n--- {name} (n={len(y)}) ---")
    print(f"  BALANCED accuracy {balanced:.3f}   (0.500 = chance)")
    print(f"  plain accuracy {m['acc']:.3f}   precision {m['prec']:.3f}")
    print(f"  recall inattentive {rec_pos:.3f}   recall attentive {rec_neg:.3f}")
    print(f"  confusion: TP {tp}  FP {fp}  TN {tn}  FN {fn}")
    print(f"  (positive = inattentive; FN = missed inattention, the costly one)")

    by_cls = defaultdict(lambda: [0, 0])
    for i, r in enumerate(meta):
        by_cls[r["cls"]][0] += int(pred[i] == y[i])
        by_cls[r["cls"]][1] += 1
    print("  per original class:")
    for cid, (ok, n) in sorted(by_cls.items()):
        label = classes[cid] if cid < len(classes) else f"class{cid}"
        print(f"    {label:<18} {ok:>5}/{n:<5} {ok / max(n,1):.3f}")
    return m


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="dataset root (contains train/valid/test)")
    ap.add_argument("--input-size", type=int, default=96, choices=(64, 96, 128),
                    help="network input; 96 is the safe budget default")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--val-subjects", nargs="*", default=DEFAULT_VAL_SUBJECTS)
    ap.add_argument("--test-subjects", nargs="*", default=DEFAULT_TEST_SUBJECTS)
    ap.add_argument("--crop", choices=("full", "face"), default="face",
                    help="'face' crops around the annotated face box, removing "
                         "the per-subject background a whole-frame model "
                         "overfits to; 'full' squashes the whole frame")
    ap.add_argument("--margin", type=float, default=1.8,
                    help="face box expansion for --crop face")
    ap.add_argument("--jitter", type=float, default=0.25,
                    help="random crop POSITION jitter, training set only")
    ap.add_argument("--scale-jitter", type=float, default=0.35,
                    help="random crop SCALE jitter, training set only")
    ap.add_argument("--out", type=Path, default=Path("inattention_int8.tflite"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1,
                    help="repeat training N times with different seeds and "
                         "report mean/std; a single run is not a measurement")
    args = ap.parse_args()

    try:
        import tensorflow as tf
    except ModuleNotFoundError:
        raise SystemExit(
            "TensorFlow is required to train and quantize.\n"
            "    pip install tensorflow\n"
            "Everything up to this point (check_dataset.py) needs only "
            "numpy + Pillow.")

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    size = args.input_size
    items, classes, attentive_id = gather(args.root)
    print(f"pooled {len(items)} annotated images across all provided splits")
    print(f"classes: {classes}")
    print(f"attentive class: {classes[attentive_id]!r} -> label 0\n")

    train_i, val_i, test_i = split_by_subject(items, args.val_subjects,
                                              args.test_subjects)
    # Augmented copies are fine for training, but validation and test must be
    # one-per-source-frame or the score counts the same picture repeatedly.
    val_i, test_i = dedup_by_source(val_i), dedup_by_source(test_i)

    all_subs = sorted({i["subject"] for i in items if i["subject"]})
    print("SUBJECT-LEVEL SPLIT (the dataset's own split leaks all 10 subjects)")
    print(f"  all      : {all_subs}")
    print(f"  train    : {sorted({i['subject'] for i in train_i})}  "
          f"n={len(train_i)}")
    print(f"  validate : {sorted({i['subject'] for i in val_i})}  n={len(val_i)}")
    print(f"  test     : {sorted({i['subject'] for i in test_i})}  n={len(test_i)}")

    if not train_i or not val_i or not test_i:
        raise SystemExit("a split came out empty - check --val/--test-subjects")

    for nm, part in (("train", train_i), ("val", val_i), ("test", test_i)):
        c = Counter(i["label"] for i in part)
        print(f"  {nm:<9} attentive {c[0]:>5}   inattentive {c[1]:>5}")

    use_face = args.crop == "face"
    print(f"\nloading images (crop={args.crop}"
          + (f", margin={args.margin}, jitter={args.jitter},"
             f" scale_jitter={args.scale_jitter}" if use_face else "")
          + ")...")
    # Jitter is training-only: validation and test must be deterministic.
    xtr, ytr = load_split(train_i, size, "train", use_face, args.margin,
                          args.jitter, args.seed, args.scale_jitter)
    xva, yva = load_split(val_i, size, "val", use_face, args.margin, 0.0)
    xte, yte = load_split(test_i, size, "test", use_face, args.margin, 0.0)

    n_params = build_model(size, tf).count_params()
    print(f"\nparameters: {n_params:,}  (int8 weights ~= {n_params / 1024:.1f} KB, "
          f"budget 54.5 KB)")
    if n_params > 55792:
        print("  WARNING: over the weight budget for the target")

    counts = Counter(ytr.tolist())
    total = sum(counts.values())
    class_weight = {c: total / (2.0 * n) for c, n in counts.items()}
    print(f"class weights (imbalance): {class_weight}")

    # Repeated runs, because a single run is not a measurement. With only 6
    # training subjects and early stopping on a 2-subject validation set,
    # identical configurations were observed to swing ~0.035 in balanced
    # accuracy and far more per class. Anything smaller than the spread below
    # is noise and must not be used to choose between configurations.
    best, results = None, []
    for k in range(args.seeds):
        seed = args.seed + k
        np.random.seed(seed)
        tf.random.set_seed(seed)
        model = build_model(size, tf)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="binary_crossentropy", metrics=["accuracy"])
        print(f"\n=== run {k + 1}/{args.seeds} (seed {seed}) ===")
        model.fit(
            xtr[..., None].astype("float32") / 255.0, ytr,
            validation_data=(xva[..., None].astype("float32") / 255.0, yva),
            epochs=args.epochs, batch_size=args.batch,
            class_weight=class_weight,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                                 restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",
                                                     patience=3, factor=0.5),
            ],
            verbose=2 if args.seeds == 1 else 0,
        )
        mv = evaluate(model, xva, yva, val_i, classes, "val", quiet=True)
        mt = evaluate(model, xte, yte, test_i, classes, "test", quiet=True)
        results.append((seed, mv, mt))
        print(f"  seed {seed}: val balanced {mv['balanced']:.3f}   "
              f"test balanced {mt['balanced']:.3f}")
        # Selection uses VALIDATION only - choosing on test would leak it.
        if best is None or mv["balanced"] > best[1]["balanced"]:
            best = (model, mv, mt, seed)

    if args.seeds > 1:
        vb = np.array([r[1]["balanced"] for r in results])
        tb = np.array([r[2]["balanced"] for r in results])
        print(f"\n{'=' * 58}")
        print(f"ACROSS {args.seeds} RUNS (identical config, different seeds)")
        print(f"  val  balanced: mean {vb.mean():.3f}  std {vb.std():.3f}  "
              f"range [{vb.min():.3f}, {vb.max():.3f}]")
        print(f"  test balanced: mean {tb.mean():.3f}  std {tb.std():.3f}  "
              f"range [{tb.min():.3f}, {tb.max():.3f}]")
        print(f"  -> differences smaller than ~{2 * tb.std():.3f} are NOISE")
        print(f"{'=' * 58}")

    model = best[0]
    print(f"\nkeeping seed {best[3]} (best VALIDATION balanced accuracy)")
    evaluate(model, xva, yva, val_i, classes, "VALIDATION (held-out subjects)")
    evaluate(model, xte, yte, test_i, classes, "TEST (held-out subjects)")

    print("\nexporting int8 tflite...")
    rep = xtr[np.random.choice(len(xtr), min(200, len(xtr)), replace=False)]
    blob = export_int8(model, rep, args.out, tf)
    print(f"  wrote {args.out}  ({len(blob) / 1024:.1f} KB)")
    report_quantization(blob, tf)

    print(f"""
next: confirm the on-target budget BEFORE any CubeMX round or flash cycle

  "C:/Users/ionca/STM32Cube/Repository/Packs/STMicroelectronics/X-CUBE-AI/\
10.2.0/Utilities/windows/stedgeai.exe" analyze --target stm32h7 -m {args.out}

  weights must be <= 55,792 B and MACC <= ~13 M.
  Then check the build's .text still ends below 0x08010000.
""")


if __name__ == "__main__":
    main()
