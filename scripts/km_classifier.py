#!/usr/bin/env python3
"""
km_classifier.py — CSE407 Dark Data Lab
RQ2: Random Forest + KM (Keyword-in-Metadata) feature framework over the
authentic corpus.

Feature groups:
  - text content : TF-IDF over a 4 KB sample taken from a random offset
  - metadata     : log1p(age_days), log1p(size_kb), extension code

Evaluation:
  - stratified 70 / 15 / 15 train / validation / test split
  - 5-fold cross-validation on train+validation only
  - the held-out test set is scored once, by the final model
  - confidence tiering (high ROT / uncertain ROT / salvageable) is applied
    to the FULL dark set, in batches, so the tier counts are not limited by
    the per-class training cap

Run on: CT203  |  Reads: /mnt/datastore/{white,grey,dark}
        Writes: /mnt/datastore/results/
"""
import os
import sys
import datetime
import json
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_config import (
    BASE, RESULTS, CLASSES, LABEL_MAP, TARGET_NAMES,
    EXT_CODES, EXT_UNKNOWN,
    THRESH_HIGH, THRESH_MED,
    RF_ESTIMATORS, RF_MAX_DEPTH, RF_MIN_LEAF, RANDOM_STATE, SAMPLE_SEED,
    READ_WIN, TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE, TFIDF_MIN_DF,
    PER_CLASS_CAP, BATCH_SIZE, TEST_SIZE, VAL_FRACTION, MIN_CLASS_SAMPLES,
)

random.seed(SAMPLE_SEED)

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from scipy.sparse import hstack

os.makedirs(RESULTS, exist_ok=True)


def vstack_safe(A, B):
    """vstack that works for both sparse and dense inputs."""
    if sp.issparse(A) or sp.issparse(B):
        return sp.vstack([A, B])
    return np.vstack([A, B])


print("=" * 60)
print("  RQ2: KM Framework — 5-fold CV + held-out test + confidence tiers")
print("=" * 60)

# ---------------------------------------------------------------------------
# 1. List files per class, apply per-class cap (random, no replacement)
# ---------------------------------------------------------------------------
class_files = {}
for category in CLASSES:
    path = f"{BASE}/{category}"
    if not os.path.exists(path):
        class_files[category] = []
        print(f"  {category}: 0 (directory missing)")
        continue
    files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
    total = len(files)
    if total > PER_CLASS_CAP:
        files = random.sample(files, PER_CLASS_CAP)
    class_files[category] = files
    print(f"  {category}: {len(files)} files (from {total} on disk)")

# ---------------------------------------------------------------------------
# 2. Load sampled files + extract features
# ---------------------------------------------------------------------------
records = []
now = datetime.datetime.now().timestamp()
for category, label in [(c, LABEL_MAP[c]) for c in CLASSES]:
    for fname in class_files[category]:
        fpath = os.path.join(BASE, category, fname)
        try:
            stat = os.stat(fpath)
            ext = os.path.splitext(fname)[1].lower()
            age_days = max(0.0, (now - stat.st_mtime) / 86400)
            size_kb = max(0.0, stat.st_size / 1024)
            with open(fpath, "r", errors="ignore") as f:
                fsize = stat.st_size
                if fsize > READ_WIN:
                    f.seek(random.randint(0, fsize - READ_WIN))
                content = f.read(READ_WIN)
            records.append(dict(filename=fname, content=content, ext=ext,
                                age_days=age_days, size_kb=size_kb,
                                true_label=category, label=label))
        except Exception:
            pass

df = pd.DataFrame(records)
print(f"\nFiles loaded: {len(df)}  "
      f"(white={len(df[df.label == 0])}  "
      f"grey={len(df[df.label == 1])}  "
      f"dark={len(df[df.label == 2])})")

# ---------------------------------------------------------------------------
# GUARD: each class must have enough samples for a stratified split
# ---------------------------------------------------------------------------
counts = {c: len(df[df.true_label == c]) for c in CLASSES}
for c, n in counts.items():
    if n < MIN_CLASS_SAMPLES:
        print(f"\n  FATAL: class '{c}' has only {n} samples "
              f"(< {MIN_CLASS_SAMPLES}).")
        print("  Cannot run StratifiedKFold or a meaningful split. Stopping.")
        print(f"  Per-class counts: {counts}")
        sys.exit(1)

# ---------------------------------------------------------------------------
# 3. Feature matrix
# ---------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES,
                        ngram_range=TFIDF_NGRAM_RANGE,
                        min_df=TFIDF_MIN_DF)
X_tfidf = tfidf.fit_transform(df["content"])

df["ext_code"] = df["ext"].map(EXT_CODES).fillna(EXT_UNKNOWN)
meta = np.column_stack([np.log1p(df["age_days"].values),
                        np.log1p(df["size_kb"].values),
                        df["ext_code"].values])
X = hstack([X_tfidf, sp.csr_matrix(meta)])
y = df["label"].values

# ---------------------------------------------------------------------------
# 4. Stratified 70/15/15 train / validation / test split
# ---------------------------------------------------------------------------
X_trainval, X_test, y_trainval, y_test, _, _ = (
    train_test_split(X, y, range(len(y)), test_size=TEST_SIZE,
                     stratify=y, random_state=RANDOM_STATE))
X_train, X_val, y_train, y_val = (
    train_test_split(X_trainval, y_trainval, test_size=VAL_FRACTION,
                     stratify=y_trainval, random_state=RANDOM_STATE))

print(f"\nSplit: train={len(y_train)}  val={len(y_val)}  "
      f"test={len(y_test)}  (test held out)")

# ---------------------------------------------------------------------------
# 5. 5-fold CV on train+validation combined
# ---------------------------------------------------------------------------
cv_X = vstack_safe(X_train, X_val)
cv_y = np.concatenate([y_train, y_val])

clf_base = RandomForestClassifier(n_estimators=RF_ESTIMATORS,
                                   max_depth=RF_MAX_DEPTH,
                                   min_samples_leaf=RF_MIN_LEAF,
                                   random_state=RANDOM_STATE,
                                   n_jobs=-1)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = cross_validate(
    clf_base, cv_X, cv_y, cv=skf,
    scoring=["accuracy", "f1_macro", "f1_weighted", "precision_macro",
             "recall_macro"],
    return_train_score=True,
)

print("\n-- 5-Fold Cross-Validation (train+validation) --")
for metric, key in [
    ("Accuracy", "test_accuracy"),
    ("F1 macro", "test_f1_macro"),
    ("F1 weighted", "test_f1_weighted"),
    ("Precision macro", "test_precision_macro"),
    ("Recall macro", "test_recall_macro"),
]:
    vals = cv_results[key]
    print(f"  {metric:<20}: {vals.mean():.4f}  (+/- {vals.std():.4f})  "
          f"folds: [{', '.join(f'{v:.3f}' for v in vals)}]")

# ---------------------------------------------------------------------------
# 6. Final model on train+validation, score the held-out TEST set
# ---------------------------------------------------------------------------
print("\n-- Final model on train+validation, evaluate on TEST --")
clf = RandomForestClassifier(n_estimators=RF_ESTIMATORS,
                              max_depth=RF_MAX_DEPTH,
                              min_samples_leaf=RF_MIN_LEAF,
                              random_state=RANDOM_STATE,
                              n_jobs=-1)
clf.fit(cv_X, cv_y)

y_pred_test = clf.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred_test)
test_f1 = f1_score(y_test, y_pred_test, average="macro")
print(classification_report(y_test, y_pred_test,
                            target_names=TARGET_NAMES))
cm = confusion_matrix(y_test, y_pred_test)
print("-- Confusion Matrix (test) --")
print(f"{'':14}{'Pred:White':>12}{'Pred:Grey':>12}{'Pred:Dark':>12}")
for i, lbl in enumerate(["True:White ", "True:Grey  ", "True:Dark  "]):
    print(f"  {lbl}{cm[i][0]:12d}{cm[i][1]:12d}{cm[i][2]:12d}")
print(f"\n  HELD-OUT TEST accuracy : {test_accuracy:.4f}")
print(f"  HELD-OUT TEST F1-macro : {test_f1:.4f}")

# ---------------------------------------------------------------------------
# 7. Confidence tiers on the FULL dark set (batched, low RAM)
# ---------------------------------------------------------------------------
print(f"\n-- Confidence Tiers on FULL dark set  "
      f"(high>={THRESH_HIGH}  uncertain>={THRESH_MED}  "
      f"salvageable<{THRESH_MED}) --")

dark_dir = f"{BASE}/dark"
all_dark = [f for f in os.listdir(dark_dir)
            if os.path.isfile(os.path.join(dark_dir, f))]
all_dark.sort()
print(f"  Total dark files: {len(all_dark)}")

high_rot, uncertain, salvageable = [], [], []
all_results = []
now_ts = datetime.datetime.now().timestamp()

for start in range(0, len(all_dark), BATCH_SIZE):
    batch = all_dark[start:start + BATCH_SIZE]
    contents, metas, names = [], [], []
    for fname in batch:
        fpath = os.path.join(dark_dir, fname)
        try:
            stat = os.stat(fpath)
            ext = os.path.splitext(fname)[1].lower()
            age_days = max(0.0, (now_ts - stat.st_mtime) / 86400)
            size_kb = max(0.0, stat.st_size / 1024)
            with open(fpath, "r", errors="ignore") as f:
                fsize = stat.st_size
                if fsize > READ_WIN:
                    f.seek(random.randint(0, fsize - READ_WIN))
                content = f.read(READ_WIN)
            if not content.strip():
                continue
            contents.append(content)
            metas.append([np.log1p(age_days), np.log1p(size_kb),
                          EXT_CODES.get(ext, EXT_UNKNOWN)])
            names.append(fname)
        except Exception:
            pass
    if not contents:
        continue
    b_tfidf = tfidf.transform(contents)
    b_meta = sp.csr_matrix(np.array(metas))
    b_X = hstack([b_tfidf, b_meta])
    b_proba = clf.predict_proba(b_X)
    b_pred = clf.predict(b_X)
    for j, fname in enumerate(names):
        p = b_proba[j]
        tier = ("high_rot" if p[2] >= THRESH_HIGH else
                "uncertain_rot" if p[2] >= THRESH_MED else "salvageable")
        rec = {"filename": fname, "true_label": "dark",
               "predicted": TARGET_NAMES[int(b_pred[j])].lower(),
               "prob_white": round(float(p[0]), 4),
               "prob_grey": round(float(p[1]), 4),
               "prob_dark": round(float(p[2]), 4),
               "tier": tier}
        all_results.append(rec)
        if tier == "high_rot":
            high_rot.append(fname)
        elif tier == "uncertain_rot":
            uncertain.append(fname)
        else:
            salvageable.append(fname)
    if (start // BATCH_SIZE) % 4 == 0:
        print(f"    processed {min(start + BATCH_SIZE, len(all_dark))}"
              f"/{len(all_dark)} dark files ...")

n_dark = len(all_results)
print(f"  Dark files total              : {n_dark}")
print(f"  High-confidence ROT (>={THRESH_HIGH:.0%}) : "
      f"{len(high_rot)} ({100 * len(high_rot) / n_dark:.1f}%)")
print(f"  Uncertain ROT ({THRESH_MED:.0%}-{THRESH_HIGH:.0%})     : "
      f"{len(uncertain)} ({100 * len(uncertain) / n_dark:.1f}%)")
print(f"  Salvageable (<{THRESH_MED:.0%})           : "
      f"{len(salvageable)} ({100 * len(salvageable) / n_dark:.1f}%)")
white_conv = sum(1 for r in all_results
                 if r["tier"] == "salvageable" and r["predicted"] == "white")
grey_conv = sum(1 for r in all_results
                if r["tier"] == "salvageable" and r["predicted"] == "grey")
print(f"    -> predicted White         : {white_conv}")
print(f"    -> predicted Grey          : {grey_conv}")

# ---------------------------------------------------------------------------
# 8. Save outputs
# ---------------------------------------------------------------------------
with open(f"{RESULTS}/classification_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
with open(f"{RESULTS}/rot_high_conf.txt", "w") as f:
    f.write("\n".join(high_rot))
with open(f"{RESULTS}/rot_uncertain.txt", "w") as f:
    f.write("\n".join(uncertain))
with open(f"{RESULTS}/salvageable_files.txt", "w") as f:
    f.write("\n".join(salvageable))
with open(f"{RESULTS}/rot_files.txt", "w") as f:
    f.write("\n".join(high_rot + uncertain))

conv_rate = 100 * len(salvageable) / n_dark if n_dark else 0
cv_summary = {k: {"mean": round(float(v.mean()), 4),
                   "std": round(float(v.std()), 4),
                   "folds": [round(float(x), 4) for x in v]}
              for k, v in cv_results.items()}

with open(f"{RESULTS}/classification_meta.json", "w") as f:
    json.dump({
        "corpus": "real",
        "per_class_cap": PER_CLASS_CAP,
        "total_files": len(df),
        "total_files_sampled": len(df),
        "split": {"train": len(y_train), "val": len(y_val),
                  "test": len(y_test)},
        "class_counts": counts,
        "total_dark": n_dark,
        "total_dark_tiered": n_dark,
        "high_conf_rot": len(high_rot),
        "uncertain_rot": len(uncertain),
        "salvageable": len(salvageable),
        "conversion_rate_pct": round(conv_rate, 2),
        "white_converted": white_conv,
        "grey_converted": grey_conv,
        "thresh_high": THRESH_HIGH,
        "thresh_med": THRESH_MED,
        # CV on train+validation
        "cv_f1_macro": round(float(cv_results["test_f1_macro"].mean()), 4),
        "cv_accuracy": round(float(cv_results["test_accuracy"].mean()), 4),
        "cv_summary": cv_summary,
        # Held-out test set (distinct from CV)
        "test_accuracy": round(float(test_accuracy), 4),
        "test_f1_macro": round(float(test_f1), 4),
        "test_confusion_matrix": cm.tolist(),
    }, f, indent=2)

print(f"\n  Saved to {RESULTS}/")
print(f"    classification_results.json  ({len(all_results)} records)")
print(f"    rot_high_conf.txt  rot_uncertain.txt  salvageable_files.txt")
print(f"    rot_files.txt")
print(f"    classification_meta.json")
