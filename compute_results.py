"""Re-runs the notebook's analysis and saves the numbers the dashboard shows.
Usage: python compute_results.py [a|b|c]   (no argument = all stages; takes a few minutes)"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from common import CSV, HERE, prepare
warnings.filterwarnings("ignore")
RS, OUT = 42, os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
stage = sys.argv[1] if len(sys.argv) > 1 else "all"
raw = pd.read_csv(CSV)
P = prepare(raw); data, X, y, groups = P["data"], P["X"], P["y"], P["groups"]
url_cols, con_cols, ext_cols = P["url"], P["con"], P["ext"]
all_cols = url_cols + con_cols + ext_cols
gkf = GroupKFold(n_splits=5)
HGB = lambda: HistGradientBoostingClassifier(random_state=RS)
S = lambda name: json.load(open(f"{OUT}/summary.json")) if name == "load" else None
summ = json.load(open(f"{OUT}/summary.json")) if os.path.exists(f"{OUT}/summary.json") else {}
save = lambda: json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)

if stage in ("a", "all"):
    feats = [c for c in raw.columns if c not in ("url", "status")]
    d1 = raw.dropna().drop_duplicates(subset="url")
    summ.update(rows_raw=len(raw), rows_clean=len(data), duplicate_urls=int(raw["url"].duplicated().sum()),
                conflicting_label_rows=int((d1.groupby(feats)["status"].nunique() > 1).sum()),
                constant_cols=P["const"], n_hostnames=int(groups.nunique()),
                n_url_features=len(url_cols), n_content_features=len(con_cols), n_external_features=len(ext_cols),
                class_counts={"Legitimate": int((y == 0).sum()), "Phishing": int((y == 1).sum())})
    parsed = data["url"].apply(lambda s: urlparse(s if "://" in s else "http://" + s))
    host = parsed.apply(lambda p: (p.hostname or "").lower()); hc = host.str.replace(r"^www\d*\.", "", regex=True)
    audit = pd.DataFrame({"starts with www.": host.str.startswith("www."),
        "has a path or query": parsed.apply(lambda p: (p.path not in ("", "/")) or bool(p.query)),
        "uses https": data["url"].str.lower().str.startswith("https://"), "average host length": hc.str.len(),
        "host has a digit": hc.str.contains(r"\d"), "host has a hyphen": hc.str.contains("-"),
        "host has a subdomain": hc.str.count(r"\.") > 1})
    audit.groupby(y.map({0: "Legitimate", 1: "Phishing"})).mean().round(3).T.to_csv(f"{OUT}/audit.csv")
    sets = {"URL only (what a typed URL gives us)": url_cols, "URL only, without nb_www": [c for c in url_cols if c != "nb_www"],
            "URL + page content": url_cols + con_cols, "URL + external lookups": url_cols + ext_cols, "All features": all_cols}
    rows = []
    for n, cols in sets.items():
        r = cross_validate(HGB(), X[cols], y, groups=groups, cv=gkf, scoring=["accuracy", "recall", "f1"])
        rows.append({"Features used": n, "Accuracy": r["test_accuracy"].mean(), "Phishing recall": r["test_recall"].mean(),
                     "F1": r["test_f1"].mean(), "F1 std": r["test_f1"].std()})
    pd.DataFrame(rows).to_csv(f"{OUT}/feature_groups.csv", index=False); save(); print("stage a done")

url_cols = [c for c in url_cols if c != "nb_www"]            # notebook decision
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RS).split(X, y, groups))
Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]

def logreg():
    return Pipeline([("log", FunctionTransformer(lambda a: np.sign(a) * np.log1p(np.abs(a)))),
                     ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=3000))])
models = {"Gradient Boosting": HGB,
          "Random Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=RS, n_jobs=-1),
          "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=100, random_state=RS, n_jobs=-1),
          "Decision Tree": lambda: DecisionTreeClassifier(max_depth=10, random_state=RS), "Logistic Regression": logreg}

if stage in ("b", "all"):
    rows = []
    for n, build in models.items():
        t = time.time()
        r = cross_validate(build(), Xtr[url_cols], ytr, groups=gtr, cv=gkf, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
        rows.append({"Model": n, "Accuracy": r["test_accuracy"].mean(), "Precision": r["test_precision"].mean(),
                     "Recall": r["test_recall"].mean(), "F1": r["test_f1"].mean(), "ROC-AUC": r["test_roc_auc"].mean(),
                     "F1 std": r["test_f1"].std(), "Seconds": time.time() - t})
    pd.DataFrame(rows).sort_values("F1", ascending=False).to_csv(f"{OUT}/models.csv", index=False)
    summ.update(train_rows=len(tr), test_rows=len(te), shared_hostnames=len(set(gtr) & set(groups.iloc[te])),
                train_phish_share=float(ytr.mean()), test_phish_share=float(yte.mean()), n_features_used=len(url_cols)); save()
    print("stage b done")

if stage in ("c", "all"):
    fm = HGB().fit(Xtr[url_cols], ytr); pred = fm.predict(Xte[url_cols]); proba = fm.predict_proba(Xte[url_cols])[:, 1]
    cm = confusion_matrix(yte, pred)
    rep = classification_report(yte, pred, target_names=["Legitimate", "Phishing"], output_dict=True)
    pd.DataFrame(rep).T.to_csv(f"{OUT}/report.csv")
    ref = HGB().fit(Xtr[all_cols], ytr); rp = ref.predict(Xte[all_cols])
    summ.update(best_model="Gradient Boosting", test_accuracy=accuracy_score(yte, pred), test_f1=f1_score(yte, pred),
                ref_accuracy=accuracy_score(yte, rp), ref_f1=f1_score(yte, rp),
                cm={"legit_ok": int(cm[0, 0]), "legit_flagged": int(cm[0, 1]), "phish_missed": int(cm[1, 0]), "phish_caught": int(cm[1, 1])})
    te_df = data.iloc[te][["url"]].copy(); te_df["label"] = np.where(yte == 1, "phishing", "legitimate")
    te_df["phishing_score"] = proba.round(4); te_df["predicted"] = np.where(pred == 1, "phishing", "legitimate")
    te_df.to_csv(f"{OUT}/test_predictions.csv", index=False)
    perm = permutation_importance(fm, Xte[url_cols], yte, n_repeats=5, random_state=RS, scoring="neg_log_loss")
    imp = pd.Series(perm.importances_mean, index=url_cols).clip(lower=0).sort_values(ascending=False)
    pd.DataFrame({"feature": imp.index, "importance": imp.values, "share": (imp / imp.sum()).values}).to_csv(f"{OUT}/importance.csv", index=False)
    st = {c: accuracy_score(yte, DecisionTreeClassifier(max_depth=1, random_state=RS).fit(Xtr[[c]], ytr).predict(Xte[[c]])) for c in url_cols}
    pd.Series(st, name="accuracy").sort_values(ascending=False).head(10).rename_axis("feature").reset_index().to_csv(f"{OUT}/single_feature.csv", index=False)
    chk = [{"Set": "All URL features", "Accuracy": accuracy_score(yte, pred), "F1": f1_score(yte, pred)}]
    for k in (1, 3, 5):
        cols = [c for c in url_cols if c not in list(imp.index[:k])]; p = HGB().fit(Xtr[cols], ytr).predict(Xte[cols])
        chk.append({"Set": f"Without top {k}", "Accuracy": accuracy_score(yte, p), "F1": f1_score(yte, p)})
    pd.DataFrame(chk).to_csv(f"{OUT}/remove_top.csv", index=False); save(); print("stage c done")
