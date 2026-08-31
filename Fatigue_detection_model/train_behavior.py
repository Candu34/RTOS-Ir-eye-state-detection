import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 0
IMG_SIZE = 64

keras.utils.set_random_seed(SEED)


def build_model(n_classes):
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="input0")
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    for filters in (8, 16, 32, 32):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(16)(x)
    x = layers.ReLU()(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="behavior")


def build_augmenter(mirror):
    steps = []
    if mirror:
        steps.append(layers.RandomFlip("horizontal"))
    steps += [
        layers.RandomTranslation(0.10, 0.10, fill_mode="constant", fill_value=128.0),
        layers.RandomZoom(0.20, 0.20, fill_mode="constant", fill_value=128.0),
        layers.RandomRotation(0.03, fill_mode="constant", fill_value=128.0),
        layers.RandomBrightness(0.15, value_range=(0.0, 255.0)),
        layers.RandomContrast(0.15),
    ]
    return keras.Sequential(steps, name="augment")


def confusion(y_true, y_pred, n):
    m = np.zeros((n, n), np.int64)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def per_class(y_true, y_pred, n):
    m = confusion(y_true, y_pred, n)
    tp = np.diag(m).astype(np.float64)
    prec = np.divide(tp, m.sum(0), out=np.zeros(n), where=m.sum(0) > 0)
    rec = np.divide(tp, m.sum(1), out=np.zeros(n), where=m.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    return prec, rec, f1, m


def report(title, y_true, y_pred, classes):
    n = len(classes)
    prec, rec, f1, m = per_class(y_true, y_pred, n)
    acc = float((y_true == y_pred).mean())
    print("\n--- %s ---" % title)
    print("accuracy %.4f    macro-F1 %.4f" % (acc, f1.mean()))
    print("%-20s %9s %9s %9s %8s" % ("class", "precision", "recall", "f1", "support"))
    for i, c in enumerate(classes):
        print("%-20s %9.2f %9.2f %9.2f %8d" % (c, prec[i], rec[i], f1[i], m[i].sum()))
    print("%-20s" % "" + "".join("%12s" % c[:11] for c in classes))
    for i, c in enumerate(classes):
        print("%-20s" % c + "".join("%12d" % v for v in m[i]))
    return acc, float(f1.mean()), rec


class MacroF1(keras.callbacks.Callback):
    def __init__(self, x, y, n_classes):
        super().__init__()
        self.x, self.y, self.n = x, y, n_classes

    def on_epoch_end(self, epoch, logs=None):
        pred = np.argmax(self.model.predict(self.x, verbose=0, batch_size=256), axis=1)
        _, _, f1, _ = per_class(self.y, pred, self.n)
        logs = logs if logs is not None else {}
        logs["val_macro_f1"] = float(f1.mean())
        print("    epoch %3d  loss %.4f  val_loss %.4f  val_acc %.4f  val_macro_f1 %.4f"
              % (epoch + 1, logs.get("loss", float("nan")),
                 logs.get("val_loss", float("nan")),
                 logs.get("val_accuracy", float("nan")), logs["val_macro_f1"]))
        sys.stdout.flush()


def convert_int8(model, x_rep, out_path):
    def representative():
        shape = (1,) + x_rep.shape[1:]
        yield [np.zeros(shape, np.float32)]
        yield [np.full(shape, 255.0, np.float32)]
        for i in range(min(400, len(x_rep))):
            yield [x_rep[i:i + 1].astype(np.float32)]

    tmp = tempfile.mkdtemp(prefix="behavior_sm_")
    try:
        saved = os.path.join(tmp, "sm")
        model.export(saved)
        conv = tf.lite.TFLiteConverter.from_saved_model(saved)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = representative
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        blob = conv.convert()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(out_path, "wb") as fh:
        fh.write(blob)
    return blob


def run_int8(blob, x_uint8):
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    preds = np.empty(len(x_uint8), np.int64)
    for i in range(len(x_uint8)):
        q = np.round(x_uint8[i].astype(np.float32) / in_scale + in_zp)
        q = np.clip(q, -128, 127).astype(np.int8)[None, ...]
        interp.set_tensor(inp["index"], q)
        interp.invoke()
        preds[i] = int(np.argmax(interp.get_tensor(out["index"])[0]))
    return preds, inp, out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=here)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--drop", default="")
    ap.add_argument("--mirror", action="store_true")
    args = ap.parse_args()

    suffix = "_mirror" if args.mirror else ""

    load = lambda n: np.load(os.path.join(args.data, n + ".npy"))
    try:
        X_train, y_train = load("X_train"), load("y_train")
        X_val, y_val = load("X_val"), load("y_val")
        X_probe, y_probe = load("X_probe"), load("y_probe")
        with open(os.path.join(args.data, "split_manifest.json")) as fh:
            manifest = json.load(fh)
    except FileNotFoundError as exc:
        sys.exit("missing %s - run prepare_behavior.py first" % exc.filename)

    classes = manifest["classes"]
    n_classes = len(classes)

    dropped = [c.strip() for c in args.drop.split(",") if c.strip()]
    unknown = [c for c in dropped if c not in classes]
    if unknown:
        sys.exit("--drop names no such class: %s (have %s)" % (unknown, classes))
    if dropped:
        keep = [c for c in classes if c not in dropped]
        remap = {classes.index(c): i for i, c in enumerate(keep)}

        def prune(x, y):
            m = np.isin(y, list(remap.keys()))
            return x[m], np.array([remap[v] for v in y[m]], np.int32)

        X_train, y_train = prune(X_train, y_train)
        X_val, y_val = prune(X_val, y_val)
        X_probe, y_probe = prune(X_probe, y_probe)
        classes = keep
        n_classes = len(classes)
        suffix += "_%dcls" % n_classes

    print("train %s   val %s   probe %s" % (X_train.shape, X_val.shape, X_probe.shape))

    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    balanced = len(y_train) / (n_classes * counts)
    weights = np.sqrt(balanced)
    weights = weights / weights.mean()
    print("%-20s %8s %10s" % ("class", "count", "weight"))
    for i, c in enumerate(classes):
        print("%-20s %8d %10.2f" % (c, counts[i], weights[i]))
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    augment = build_augmenter(args.mirror)
    train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                .shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)
                .batch(args.batch)
                .map(lambda x, y: (augment(tf.cast(x, tf.float32), training=True), y),
                     num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((X_val.astype(np.float32), y_val))
              .batch(256).prefetch(tf.data.AUTOTUNE))

    model = build_model(n_classes)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    callbacks = [
        MacroF1(X_val.astype(np.float32), y_val, n_classes),
        keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                      patience=args.patience, restore_best_weights=True,
                                      verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max", factor=0.5,
                                          patience=5, min_lr=1e-5, verbose=1),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
              class_weight=class_weight, callbacks=callbacks, verbose=2)

    pred_val = np.argmax(model.predict(X_val.astype(np.float32), verbose=0, batch_size=256), 1)
    f_acc, f_f1, f_rec = report("float / validation", y_val, pred_val, classes)
    pred_probe = np.argmax(model.predict(X_probe.astype(np.float32), verbose=0, batch_size=256), 1)
    report("float / cross-camera probe", y_probe, pred_probe, classes)

    keras_path = os.path.join(args.data, "behavior%s_model.keras" % suffix)
    model.save(keras_path)

    tflite_path = os.path.join(args.data, "behavior%s_int8.tflite" % suffix)
    blob = convert_int8(model, X_train.astype(np.float32), tflite_path)
    q_val, inp, out = run_int8(blob, X_val)
    q_acc, q_f1, q_rec = report("int8 / validation", y_val, q_val, classes)
    q_probe, _, _ = run_int8(blob, X_probe)
    report("int8 / cross-camera probe", y_probe, q_probe, classes)

    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    print("\ninput  scale %.8f  zero_point %d" % (in_scale, in_zp))
    print("output scale %.8f  zero_point %d" % (out_scale, out_zp))
    for i, c in enumerate(classes):
        print("    %d  %-20s %s" % (i, c, manifest["lcd_labels"][c]))

    X_val_m = X_val[:, :, ::-1, :]
    m_float = np.argmax(model.predict(X_val_m.astype(np.float32), verbose=0, batch_size=256), 1)
    m_int8, _, _ = run_int8(blob, X_val_m)

    print("\nparams %d   tflite %d bytes" % (model.count_params(), len(blob)))
    print("%-10s %10s %10s %14s" % ("", "accuracy", "macro-F1", "acc mirrored"))
    print("%-10s %10.4f %10.4f %14.4f" % ("float", f_acc, f_f1, (m_float == y_val).mean()))
    print("%-10s %10.4f %10.4f %14.4f" % ("int8", q_acc, q_f1, (m_int8 == y_val).mean()))
    if "safe_driving" in classes:
        safe = classes.index("safe_driving")
        print("safe_driving recall: float %.2f  int8 %.2f" % (f_rec[safe], q_rec[safe]))


if __name__ == "__main__":
    main()
