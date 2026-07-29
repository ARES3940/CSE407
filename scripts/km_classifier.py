#!/usr/bin/env python3
import os, datetime, json, random
random.seed(7)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix
from scipy.sparse import hstack

BASE    = "/mnt/datastore"
RESULTS = "/mnt/datastore/results"
os.makedirs(RESULTS, exist_ok=True)

THRESH_HIGH = 0.80
THRESH_MED  = 0.60

print("=" * 60)
print("  RQ2: KM Framework — 5-fold CV + Confidence Scoring")
print("=" * 60)

records = []
now = datetime.datetime.now().timestamp()
for category, label in [("white",0), ("grey",1), ("dark",2)]:
    path = f"{BASE}/{category}"
    if not os.path.exists(path): continue
    for fname in os.listdir(path):
        fpath = os.path.join(path, fname)
        if not os.path.isfile(fpath): continue
        try:
            stat     = os.stat(fpath)
            ext      = os.path.splitext(fname)[1].lower()
            age_days = (now - stat.st_mtime) / 86400
            size_kb  = stat.st_size / 1024
            READ_WIN = 4000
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
      f"(white={len(df[df.label==0])}  "
      f"grey={len(df[df.label==1])}  "
      f"dark={len(df[df.label==2])})")

tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1,2), min_df=3)
X_tfidf = tfidf.fit_transform(df["content"])

ext_map = {".csv":0, ".json":1, ".log":2, ".bak":3, ".tmp":4}
df["ext_code"] = df["ext"].map(ext_map).fillna(5)
meta = np.column_stack([np.log1p(df["age_days"].values),
                        np.log1p(df["size_kb"].values),
                        df["ext_code"].values])
X = hstack([X_tfidf, sp.csr_matrix(meta)])
y = df["label"].values

clf_base = RandomForestClassifier(n_estimators=200, max_depth=12,
                                   min_samples_leaf=3, random_state=42, n_jobs=-1)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    clf_base, X, y, cv=skf,
    scoring=["accuracy","f1_macro","f1_weighted","precision_macro","recall_macro"],
    return_train_score=True
)

print("\n-- 5-Fold Cross-Validation Summary --")
for metric, key in [
    ("Accuracy",        "test_accuracy"),
    ("F1 macro",        "test_f1_macro"),
    ("F1 weighted",     "test_f1_weighted"),
    ("Precision macro", "test_precision_macro"),
    ("Recall macro",    "test_recall_macro"),
]:
    vals = cv_results[key]
    print(f"  {metric:<20}: {vals.mean():.4f}  (+/- {vals.std():.4f})  "
          f"folds: [{', '.join(f'{v:.3f}' for v in vals)}]")

print("\n-- Training final model on full dataset --")
clf = RandomForestClassifier(n_estimators=200, max_depth=12,
                              min_samples_leaf=3, random_state=42, n_jobs=-1)
clf.fit(X, y)
y_pred  = clf.predict(X)
y_proba = clf.predict_proba(X)

print(classification_report(y, y_pred, target_names=["White","Grey","Dark"]))
cm = confusion_matrix(y, y_pred)
print("-- Confusion Matrix --")
print(f"{'':14}{'Pred:White':>12}{'Pred:Grey':>12}{'Pred:Dark':>12}")
for i, lbl in enumerate(["True:White ","True:Grey  ","True:Dark  "]):
    print(f"  {lbl}{cm[i][0]:12d}{cm[i][1]:12d}{cm[i][2]:12d}")

print(f"\n-- Confidence Tiers  (high≥{THRESH_HIGH}  uncertain≥{THRESH_MED}  salvageable<{THRESH_MED}) --")
dark_mask = df["true_label"] == "dark"
dark_df   = df[dark_mask].copy().reset_index(drop=True)
dark_prob = y_proba[dark_mask.values]

dark_df["prob_white"] = dark_prob[:,0]
dark_df["prob_grey"]  = dark_prob[:,1]
dark_df["prob_dark"]  = dark_prob[:,2]
dark_df["predicted"]  = clf.predict(X[dark_mask.values])

high_rot    = dark_df[dark_df["prob_dark"] >= THRESH_HIGH]
uncertain   = dark_df[(dark_df["prob_dark"] >= THRESH_MED) & (dark_df["prob_dark"] < THRESH_HIGH)]
salvageable = dark_df[dark_df["prob_dark"] <  THRESH_MED]

print(f"  Dark files total             : {len(dark_df)}")
print(f"  High-confidence ROT (>={THRESH_HIGH:.0%}) : {len(high_rot)} ({100*len(high_rot)/len(dark_df):.1f}%)")
print(f"  Uncertain ROT ({THRESH_MED:.0%}-{THRESH_HIGH:.0%})     : {len(uncertain)} ({100*len(uncertain)/len(dark_df):.1f}%)")
print(f"  Salvageable (<{THRESH_MED:.0%})           : {len(salvageable)} ({100*len(salvageable)/len(dark_df):.1f}%)")
print(f"    -> predicted White         : {int((salvageable['predicted']==0).sum())}")
print(f"    -> predicted Grey          : {int((salvageable['predicted']==1).sum())}")

all_results = []
for i, row in df.iterrows():
    p = y_proba[i]
    all_results.append({
        "filename"  : row["filename"],
        "true_label": row["true_label"],
        "predicted" : ["white","grey","dark"][int(clf.predict(X[i])[0])],
        "prob_white": round(float(p[0]),4),
        "prob_grey" : round(float(p[1]),4),
        "prob_dark" : round(float(p[2]),4),
        "tier"      : ("high_rot"      if p[2] >= THRESH_HIGH else
                       "uncertain_rot" if p[2] >= THRESH_MED  else
                       "salvageable"),
    })

with open(f"{RESULTS}/classification_results.json","w") as f: json.dump(all_results, f, indent=2)
with open(f"{RESULTS}/rot_high_conf.txt","w")           as f: f.write("\n".join(high_rot["filename"].tolist()))
with open(f"{RESULTS}/rot_uncertain.txt","w")           as f: f.write("\n".join(uncertain["filename"].tolist()))
with open(f"{RESULTS}/salvageable_files.txt","w")       as f: f.write("\n".join(salvageable["filename"].tolist()))
with open(f"{RESULTS}/rot_files.txt","w")               as f:
    all_rot = pd.concat([high_rot, uncertain])
    f.write("\n".join(all_rot["filename"].tolist()))

conv_rate = 100 * len(salvageable) / len(dark_df) if len(dark_df) else 0
cv_summary = {k: {"mean": round(float(v.mean()),4), "std": round(float(v.std()),4),
                   "folds": [round(float(x),4) for x in v]}
              for k, v in cv_results.items()}

with open(f"{RESULTS}/classification_meta.json","w") as f:
    json.dump({
        "total_files"        : len(df),
        "total_dark"         : len(dark_df),
        "high_conf_rot"      : len(high_rot),
        "uncertain_rot"      : len(uncertain),
        "salvageable"        : len(salvageable),
        "conversion_rate_pct": round(conv_rate,2),
        "white_converted"    : int((salvageable["predicted"]==0).sum()),
        "grey_converted"     : int((salvageable["predicted"]==1).sum()),
        "thresh_high"        : THRESH_HIGH,
        "thresh_med"         : THRESH_MED,
        "cv_f1_macro"        : round(float(cv_results["test_f1_macro"].mean()),4),
        "cv_accuracy"        : round(float(cv_results["test_accuracy"].mean()),4),
        "cv_summary"         : cv_summary,
    }, f, indent=2)

print(f"\n  Saved to {RESULTS}/")
print(f"    classification_results.json  ({len(all_results)} records)")
print(f"    rot_high_conf.txt  rot_uncertain.txt  salvageable_files.txt")
print(f"    classification_meta.json")
