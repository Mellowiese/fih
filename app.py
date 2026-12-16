"""Phishing URL detection - model report dashboard.  Run:  streamlit run app.py"""
import json, os
import altair as alt
import pandas as pd
import numpy as np
from urllib.parse import urlparse
import streamlit as st
from common import CSV, HERE, prepare
from model_utils import GROUPS, explain, load_bundle, load_metrics, score, verdict
from synth import LEGIT_KINDS, PHISH_KINDS, generate

TEAL, RED, AMBER, INK = "#0E7C86", "#C8452D", "#E0A526", "#14202B"
R = os.path.join(HERE, "results")
st.set_page_config(page_title="Phishing URL Detection - Model Report", page_icon="🛡️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500;700&family=Instrument+Sans:wght@400;600&display=swap');
html, body, [class*="st-"], button { font-family: 'Instrument Sans', system-ui, sans-serif; }
h1, h2, h3 { font-family: 'Newsreader', Georgia, serif !important; letter-spacing: -0.01em; }
.hero h1 { font-size: 2.5rem; line-height: 1.15; margin: 0 0 .4rem; max-width: 22ch; }
.hero p { max-width: 70ch; color: #3b4b58; }
.ledger { display: flex; height: 54px; border-radius: 4px; overflow: hidden; margin: 1.2rem 0 .5rem; }
.ledger div { display: flex; align-items: center; justify-content: center; color: #fff; font-weight: 600; font-size: .95rem; }
.key { display: flex; gap: 1.4rem; flex-wrap: wrap; font-size: .9rem; color: #3b4b58; }
.key i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; }
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_results():
    g = lambda n: pd.read_csv(os.path.join(R, n))
    return (json.load(open(os.path.join(R, "summary.json"))), pd.read_csv(os.path.join(R, "audit.csv"), index_col=0), g("feature_groups.csv"),
            g("models.csv"), g("report.csv").set_index("Unnamed: 0"), g("importance.csv"), g("single_feature.csv"),
            g("remove_top.csv"), g("test_predictions.csv"))


@st.cache_data
def load_data(path):
    raw = pd.read_csv(path)
    P = prepare(raw)
    kept = set(P["data"]["url"])
    raw["kept after cleaning"] = raw["url"].isin(kept)
    raw["scheme"] = raw["url"].str.extract(r"^(https?)://", expand=False).fillna("other")
    means = P["X"].groupby(P["y"].map({0: "legitimate", 1: "phishing"}).values).mean()
    return raw, P["ext"], P["con"], means


try:
    S, audit, groups_t, models_t, report, imp, single, remove, preds = load_results()
except FileNotFoundError:
    st.error("The results folder is missing. Run  python compute_results.py  once, then restart the app.")
    st.stop()
if not os.path.exists(CSV):
    st.error("dataset_B_05_2020.csv must be in the same folder as app.py.")
    st.stop()
raw, EXT, CON, means = load_data(CSV)
cm = S["cm"]
bar = lambda c, **kw: st.altair_chart(c, width="stretch", **kw)


# ------------------------------------------------------------------ sidebar (settings for the scoring tabs)
@st.cache_resource
def get_bundle():
    return load_bundle()

try:
    bundle, mm = get_bundle(), load_metrics()
except Exception as e:  # usually a scikit-learn version mismatch
    bundle, mm = None, None
    model_error = e
side_top = st.sidebar.container()
st.sidebar.header("Settings")
st.sidebar.caption("Used by the three scoring tabs: Check one URL, Test your own URL list, Synthetic stress test.")
scheme = st.sidebar.radio("If a URL has no http:// or https://, assume", ["https", "http"], index=0,
                          help="The dataset's URLs always include a scheme, and 'no https' is a warning sign for the model.")
threshold = st.sidebar.slider("Phishing threshold", 0.10, 0.90, 0.50, 0.05,
                              help="Scores at or above this are called phishing. Lower = catch more phishing, flag more legitimate sites.")
band = st.sidebar.slider("'Unsure' band (+/-)", 0.0, 0.30, 0.15, 0.05,
                         help="Scores this close to the threshold are shown as 'Unsure' instead of a hard yes/no.")
rate_label = st.sidebar.select_slider("Expected share of phishing among URLs",
    options=["As in training (about 49%)", "10%", "5%", "1%", "0.1%"],
    help="The model was trained on a 50/50 mix. Real traffic is mostly legitimate. This re-weights the score to a more realistic mix.")
expected_rate = None if rate_label.startswith("As in") else float(rate_label.strip("%")) / 100
if expected_rate:
    st.sidebar.caption("Scores are re-weighted for this phishing rate, so a threshold of 0.5 will call very few URLs phishing.")
st.sidebar.divider()
if mm:
    st.sidebar.caption(f"Scoring model: Gradient Boosting on {mm['n_features']} URL-text features computed from a typed URL. "
                       f"Cross-validated accuracy {mm['cv_accuracy']:.1%}, F1 {mm['cv_f1']:.3f}. "
                       "The other tabs report the notebook's own model.")


def norm_label(v):
    s = str(v).strip().lower()
    if s in ("phishing", "phish", "1", "true", "bad", "malicious"): return "phishing"
    if s in ("legitimate", "legit", "0", "false", "good", "benign"): return "legitimate"
    return None


def run(df):
    X, p, p_adj = score(df["url"].astype(str).tolist(), bundle, scheme, expected_rate)
    out = df.copy().reset_index(drop=True)
    out["phishing_score"] = np.round(p_adj, 4)
    out["verdict"] = [verdict(v, threshold, band) for v in p_adj]
    out["predicted"] = np.where(p_adj >= threshold, "phishing", "legitimate")
    return out, X


def show_results(out, X, key):
    c1, c2, c3 = st.columns(3)
    c1.metric("URLs scored", f"{len(out):,}")
    c2.metric("Called phishing", f"{(out.predicted == 'phishing').mean():.1%}")
    c3.metric("In the 'Unsure' band", f"{out.verdict.str.startswith('Unsure').mean():.1%}")
    if "label" in out.columns and out["label"].notna().any():
        lab = out[out["label"].notna()]
        y, yh = lab["label"] == "phishing", lab["predicted"] == "phishing"
        tp, fp, fn, tn = int((y & yh).sum()), int((~y & yh).sum()), int((y & ~yh).sum()), int((~y & ~yh).sum())
        acc, rec, prec = (tp + tn) / max(len(lab), 1), tp / max(tp + fn, 1), tp / max(tp + fp, 1)
        st.subheader("Accuracy against your labels")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{acc:.1%}"); b.metric("Phishing caught (recall)", f"{rec:.1%}")
        c.metric("Alert precision", f"{prec:.1%}"); d.metric("F1", f"{2 * prec * rec / max(prec + rec, 1e-9):.3f}")
        st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["True: legitimate", "True: phishing"],
                     columns=["Predicted: legitimate", "Predicted: phishing"]), width="stretch")
        if "scenario" in lab.columns:
            st.subheader("Accuracy by scenario")
            g = lab.assign(correct=lab["label"] == lab["predicted"]).groupby(["scenario", "label"]).agg(
                urls=("url", "size"), accuracy=("correct", "mean"), avg_score=("phishing_score", "mean")).reset_index()
            g["accuracy"], g["avg_score"] = (g["accuracy"] * 100).round(1), g["avg_score"].round(3)
            st.dataframe(g.sort_values("accuracy"), width="stretch", hide_index=True)
        wrong = lab[lab["label"] != lab["predicted"]]
        with st.expander(f"Mistakes ({len(wrong)})"):
            st.dataframe(wrong[[c for c in ["url", "label", "predicted", "phishing_score", "scenario"] if c in wrong.columns]],
                         width="stretch", hide_index=True)
    st.subheader("Results")
    st.dataframe(out, width="stretch", hide_index=True)
    with st.expander("The model's input columns for each URL"):
        st.dataframe(X, width="stretch")
    st.download_button("Download results with all feature columns (CSV)", pd.concat([out, X], axis=1).to_csv(index=False).encode("utf-8"),
                       file_name="phishing_results.csv", mime="text/csv", key=f"dl_{key}")


# ------------------------------------------------------------------ "my latest test" mode: the report tabs follow the data you test
NB = dict(S)  # the notebook's own numbers, kept for comparison


def set_active(name, raw):
    """Remember the data being tested; rerun once so the report tabs above pick it up."""
    sig = (name, len(raw), hash(tuple(raw["url"].astype(str).head(50))), tuple(raw.columns))
    if st.session_state.get("active_sig") != sig:
        st.session_state.update(active={"name": name, "raw": raw}, active_sig=sig, _switch=True)
        st.rerun()


active = st.session_state.get("active")
if st.session_state.pop("_switch", False):
    st.session_state["view"] = "My latest test"
side_top.radio("Show the report tabs for", ["Notebook dataset"] + (["My latest test"] if active else []), key="view",
               help="After you test a labelled CSV or run the synthetic test, choose 'My latest test' to see the report tabs for your data.")
TEST = bool(active) and st.session_state.get("view") == "My latest test" and bundle is not None
if TEST:
    A_out, A_X = run(active["raw"])
    lab_mask = A_out["label"].notna().values
    lab = A_out[lab_mask]
    y_, p_ = (lab["label"] == "phishing").values, (lab["predicted"] == "phishing").values
    tp, fp, fn, tn = int((y_ & p_).sum()), int((~y_ & p_).sum()), int((y_ & ~p_).sum()), int((~y_ & ~p_).sum())
    d = lambda a, b: a / b if b else 0.0
    cm = {"legit_ok": tn, "legit_flagged": fp, "phish_missed": fn, "phish_caught": tp}
    pr, rc = d(tp, tp + fp), d(tp, tp + fn)
    nr, nc = d(tn, tn + fn), d(tn, tn + fp)
    f1p, f1n = d(2 * pr * rc, pr + rc), d(2 * nr * nc, nr + nc)
    report = pd.DataFrame({"precision": [nr, pr, (nr + pr) / 2], "recall": [nc, rc, (nc + rc) / 2], "f1-score": [f1n, f1p, (f1n + f1p) / 2],
                           "support": [tn + fp, tp + fn, len(lab)]}, index=["Legitimate", "Phishing", "macro avg"])
    preds = lab[[c for c in ["url", "label", "phishing_score", "predicted", "scenario"] if c in lab.columns]].reset_index(drop=True)
    S = {**S, "test_accuracy": d(tp + tn, len(lab)), "test_f1": f1p, "test_rows": len(lab)}


def test_overview():
    c = st.columns(4)
    c[0].metric("Accuracy on your file", f"{S['test_accuracy']:.1%}")
    c[1].metric("F1", f"{S['test_f1']:.3f}")
    c[2].metric("Phishing missed", f"{d(cm['phish_missed'], cm['phish_missed'] + cm['phish_caught']):.1%}")
    c[3].metric("Legitimate flagged", f"{d(cm['legit_flagged'], cm['legit_flagged'] + cm['legit_ok']):.1%}")
    st.subheader("About this test")
    st.markdown(f"- **Source:** {active['name']}\n- **URLs:** {len(A_out):,} scored, {len(lab):,} with a label\n"
                f"- **Model:** the scoring model ({mm['n_features']} URL-text features), trained on the dataset\n"
                f"- **Settings:** threshold {threshold:.2f}, unsure band +/-{band:.2f}, phishing share: {rate_label}, no-scheme URLs assumed {scheme}")
    st.caption("Change the sidebar settings and every tab follows. Choose 'Notebook dataset' in the sidebar to go back to the notebook's results.")


def test_records():
    st.subheader("Your URLs")
    c1, c2, c3 = st.columns(3)
    cls = c1.multiselect("Label", ["legitimate", "phishing"], ["legitimate", "phishing"])
    vd = c2.multiselect("Verdict", sorted(A_out.verdict.unique()), sorted(A_out.verdict.unique()))
    q = c3.text_input("URL contains", key="tq")
    f = A_out[A_out.label.isin(cls) & A_out.verdict.isin(vd)]
    if q: f = f[f.url.str.contains(q, case=False, regex=False)]
    cols = st.multiselect("Feature columns", list(A_X.columns), ["length_url", "nb_dots", "nb_hyphens", "ratio_digits_url", "phish_hints", "https_token"], key="tcols")
    st.caption(f"{len(f):,} of {len(A_out):,} URLs")
    st.dataframe(pd.concat([f, A_X.loc[f.index, cols]], axis=1), width="stretch", hide_index=True, height=330)
    if len(f):
        pick = st.selectbox("Inspect one URL (first 300 shown)", f.url.head(300).tolist(), key="tpick")
        i = A_out.index[A_out.url == pick][0]
        r = A_out.loc[i]
        st.write(f"Score **{r.phishing_score:.2f}**, verdict **{r.verdict}**, label **{r.label}**.")
        ref = bundle["reference"]
        st.dataframe(pd.DataFrame({"feature": A_X.columns, "this URL": A_X.loc[i].round(3).values,
                                   "typical legitimate": [round(ref[c]["legit_mean"], 3) for c in A_X.columns],
                                   "typical phishing": [round(ref[c]["phishing_mean"], 3) for c in A_X.columns]}),
                     width="stretch", hide_index=True, height=300)


def audit_of(df):
    ps = df["url"].apply(lambda s: urlparse(s if "://" in s else "http://" + s))
    host = ps.apply(lambda p: (p.hostname or "").lower()); hc = host.str.replace(r"^www\d*\.", "", regex=True)
    a = pd.DataFrame({"starts with www.": host.str.startswith("www."), "has a path or query": ps.apply(lambda p: (p.path not in ("", "/")) or bool(p.query)),
                      "uses https": df["url"].str.lower().str.startswith("https://"), "average host length": hc.str.len(),
                      "host has a digit": hc.str.contains(r"\d"), "host has a hyphen": hc.str.contains("-"), "host has a subdomain": hc.str.count(r"\.") > 1})
    return a.groupby(df["label"].str.capitalize().values).mean().T.round(3)


def test_checks():
    st.subheader("Is your file built like the training data?")
    c = st.columns(3)
    c[0].metric("URLs", f"{len(A_out):,}")
    c[1].metric("With a label", f"{len(lab):,}")
    c[2].metric("Phishing share of labels", f"{d(int(y_.sum()), len(lab)):.0%}")
    mine = audit_of(lab).reindex(columns=["Legitimate", "Phishing"])
    both = pd.concat({"Notebook": audit, "Your file": mine}, axis=1)
    both.columns = [f"{a}: {b}" for a, b in both.columns]
    st.dataframe(both, width="stretch")
    long = both.drop(index="average host length").reset_index(names="trait").melt("trait", var_name="group", value_name="share")
    bar(alt.Chart(long).mark_bar().encode(y=alt.Y("trait:N", title=None), x=alt.X("share:Q", axis=alt.Axis(format="%")), yOffset="group:N",
        color=alt.Color("group:N", title=None), tooltip=["trait", "group", alt.Tooltip("share:Q", format=".1%")]).properties(height=380))
    st.caption("If your file's legitimate URLs look very different from the notebook's (for example, all start with www.), accuracy on it may not be comparable.")


def test_models():
    st.subheader("Is the model consistent on your data?")
    t = pd.DataFrame([("Notebook model, test on unseen dataset URLs", NB["test_accuracy"], NB["test_f1"]),
                      ("Scoring model, cross-validated on the dataset", mm["cv_accuracy"], mm["cv_f1"]),
                      ("Scoring model, on YOUR file", S["test_accuracy"], S["test_f1"])], columns=["Result", "Accuracy", "F1"])
    bar(alt.Chart(t).mark_bar().encode(y=alt.Y("Result:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("Accuracy:Q", scale=alt.Scale(domain=[0.5, 1]), axis=alt.Axis(format="%")),
        color=alt.condition(alt.datum.Result == "Scoring model, on YOUR file", alt.value(RED), alt.value(TEAL)), tooltip=["Result", alt.Tooltip("Accuracy:Q", format=".1%")]).properties(height=170))
    st.dataframe(t.round(4), width="stretch", hide_index=True)
    gap = S["test_accuracy"] - mm["cv_accuracy"]
    st.info(f"Your file scores {abs(gap) * 100:.1f} points {'above' if gap >= 0 else 'below'} the dataset's cross-validated accuracy. "
            "A gap of 1 to 3 points is close; much larger means your data differs from the training data. "
            + ("With fewer than 200 labelled URLs the number is noisy." if len(lab) < 200 else ""))


def test_importance():
    from sklearn.inspection import permutation_importance
    if y_.min() == y_.max():
        st.warning("Feature importance needs both legitimate and phishing labels in your file.")
        return
    Xl = A_X.loc[lab_mask, bundle["features"]]
    perm = permutation_importance(bundle["model"], Xl, y_.astype(int), n_repeats=5, random_state=42, scoring="neg_log_loss")
    s_ = pd.Series(perm.importances_mean, index=bundle["features"]).clip(lower=0).sort_values(ascending=False)
    top = pd.DataFrame({"feature": s_.index, "share": (s_ / max(s_.sum(), 1e-12)).values}).head(12)
    st.subheader("Features the model leaned on for YOUR URLs")
    bar(alt.Chart(top).mark_bar(color=RED).encode(y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("share:Q", axis=alt.Axis(format="%"), title="Share of total importance"),
        tooltip=["feature", alt.Tooltip("share:Q", format=".1%")]).properties(height=320))
    st.caption("Measured on your file with the scoring model. Compare with the notebook's top features by switching the sidebar back to 'Notebook dataset'.")

# ------------------------------------------------------------------ header
n_te = S["test_rows"]
segs = [("legit_ok", TEAL, "#fff", "Legitimate, passed"), ("legit_flagged", AMBER, INK, "Legitimate, flagged"),
        ("phish_missed", "#7A2616", "#fff", "Phishing, missed"), ("phish_caught", RED, "#fff", "Phishing, caught")]
ledger = "".join(f'<div style="flex:{cm[k]};background:{bg};color:{fg}" title="{lab}: {cm[k]}">{cm[k]:,}</div>' for k, bg, fg, lab in segs)
key = "".join(f'<span><i style="background:{bg}"></i>{lab}</span>' for _, bg, _, lab in segs)
hero_p = (f"Your test: <b>{active['name']}</b>. The scoring model judged {S['test_accuracy']:.1%} of {n_te:,} labelled URLs correctly." if TEST else
          f"Gradient Boosting, trained only on features computed from the URL, judged {S['test_accuracy']:.1%} of {n_te:,} websites "
          "it had never seen. CST 9/L Machine Learning, Hannousse &amp; Yahiouche dataset (May 2020).")
st.markdown(f"""<div class="hero"><h1>Can a URL's text alone give a phishing site away?</h1>
<p>{hero_p}</p>
<div class="ledger" role="img" aria-label="Test set outcomes">{ledger}</div><div class="key">{key}</div></div>""", unsafe_allow_html=True)
st.write("")
tabs = st.tabs(["Overview", "Dataset records", "Data checks", "Models", "Final test", "What the model uses",
                "Check one URL", "Test your own URL list", "Synthetic stress test", "Limits"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    if TEST:
        test_overview()
    else:
        c = st.columns(4)
        c[0].metric("Test accuracy", f"{S['test_accuracy']:.1%}")
        c[1].metric("Test F1", f"{S['test_f1']:.3f}")
        c[2].metric("Phishing missed", f"{cm['phish_missed'] / (cm['phish_missed'] + cm['phish_caught']):.1%}")
        c[3].metric("Legitimate flagged", f"{cm['legit_flagged'] / (cm['legit_flagged'] + cm['legit_ok']):.1%}")
        st.subheader("What was done")
        st.markdown(
            f"1. **Loaded** {S['rows_raw']:,} URLs with 87 features, half phishing and half legitimate.\n"
            f"2. **Cleaned** to {S['rows_clean']:,} rows (one row per URL, one per identical feature set).\n"
            "3. **Audited** the data for collection bias, such as legitimate URLs starting with `www.`.\n"
            f"4. **Split features** into URL ({S['n_url_features']}), page content ({S['n_content_features']}) and outside lookups "
            f"({S['n_external_features']}). Only URL features exist when a user types a link.\n"
            f"5. **Compared 5 models** with cross-validation grouped by website, then tested the winner once on {n_te:,} unseen URLs.\n"
            "6. **Checked for shortcuts** by removing the top features and retraining.")

# ------------------------------------------------------------------ dataset records
with tabs[1]:
    if TEST:
        test_records()
    else:
        st.subheader("Browse the records")
        c1, c2, c3, c4 = st.columns([1.3, 1, 1.4, 1.2])
        cls = c1.multiselect("Class", ["legitimate", "phishing"], ["legitimate", "phishing"])
        kept = c2.checkbox("Only rows kept after cleaning", True)
        q = c3.text_input("URL contains", placeholder="e.g. login")
        lo, hi = int(raw.length_url.min()), int(raw.length_url.max())
        rng = c4.slider("URL length", lo, hi, (lo, hi))
        f = raw[raw.status.isin(cls) & raw.length_url.between(*rng)]
        if kept: f = f[f["kept after cleaning"]]
        if q: f = f[f.url.str.contains(q, case=False, regex=False)]
        cols = st.multiselect("Columns", [c for c in raw.columns if c != "url"],
                              ["status", "length_url", "length_hostname", "nb_dots", "nb_hyphens", "ratio_digits_url", "phish_hints", "https_token"])
        st.caption(f"{len(f):,} of {len(raw):,} records")
        st.dataframe(f[["url"] + cols], width="stretch", hide_index=True, height=330)
        st.download_button("Download these records (CSV)", f.to_csv(index=False).encode(), "records.csv", "text/csv")

        st.subheader("Inspect one record")
        if len(f):
            pick = st.selectbox("Choose a URL (first 300 shown)", f.url.head(300).tolist())
            row = raw[raw.url == pick].iloc[0]
            label = row.status
            hit = preds[preds.url == pick]
            if len(hit):
                h = hit.iloc[0]
                msg = f"Test-set URL: the model said **{h.predicted}** (score {h.phishing_score:.2f}); the dataset says **{label}**."
                (st.success if h.predicted == label else st.error)(msg)
            else:
                st.info(f"Labelled **{label}**. This URL was in the training part, so the model had already seen it.")
            feats = [c for c in means.columns]
            t = pd.DataFrame({"feature": feats, "this URL": [row[c] for c in feats],
                              "avg legitimate": means.loc["legitimate", feats].round(3).values,
                              "avg phishing": means.loc["phishing", feats].round(3).values})
            t["type"] = ["external lookup" if c in EXT else "page content" if c in CON else "URL text" for c in feats]
            kind = st.radio("Feature type", ["URL text", "page content", "external lookup"], horizontal=True)
            st.dataframe(t[t.type == kind].drop(columns="type"), width="stretch", hide_index=True, height=300)

# ------------------------------------------------------------------ data checks
with tabs[2]:
    if TEST:
        test_checks()
    else:
        st.subheader("Cleaning")
        c = st.columns(4)
        c[0].metric("Rows loaded", f"{S['rows_raw']:,}")
        c[1].metric("After cleaning", f"{S['rows_clean']:,}", f"-{S['rows_raw'] - S['rows_clean']}", delta_color="off")
        c[2].metric("Conflicting labels", S["conflicting_label_rows"])
        c[3].metric("Distinct websites", f"{S['n_hostnames']:,}")
        st.caption("Constant columns dropped: " + ", ".join(S["constant_cols"]))
        st.subheader("Bias audit: do the two classes look different for reasons other than phishing?")
        a = audit.drop(index="average host length")
        long = a.reset_index().melt("index", var_name="class", value_name="share")
        bar(alt.Chart(long).mark_bar().encode(
            y=alt.Y("index:N", title=None, sort="-x"), x=alt.X("share:Q", title="Share of URLs", axis=alt.Axis(format="%")),
            yOffset="class:N", color=alt.Color("class:N", scale=alt.Scale(domain=["Legitimate", "Phishing"], range=[TEAL, RED]), title=None),
            tooltip=["index", "class", alt.Tooltip("share:Q", format=".1%")]).properties(height=300))
        st.markdown(f"No trait is 100% or 0% in one class, so there is no hard shortcut. But **`www.`** is skewed "
                    f"({audit.loc['starts with www.', 'Legitimate']:.0%} of legitimate vs {audit.loc['starts with www.', 'Phishing']:.0%} "
                    "of phishing), which looks like a collection quirk, so `nb_www` was removed from the model at no cost in score.")

# ------------------------------------------------------------------ models
with tabs[3]:
    if TEST:
        test_models()
    else:
        st.subheader("Which features help? (grouped cross-validation, Gradient Boosting)")
        bar(alt.Chart(groups_t).mark_bar(color=TEAL).encode(x=alt.X("F1:Q", scale=alt.Scale(domain=[0.8, 1])),
            y=alt.Y("Features used:N", sort="-x", title=None), tooltip=["Features used", alt.Tooltip("F1:Q", format=".4f")]).properties(height=200))
        st.caption(f"URL-only reaches F1 {groups_t.F1[1]:.3f}. Page content and outside lookups add up to "
                   f"{groups_t.F1.iloc[-1] - groups_t.F1[1]:.3f}, but a typed URL does not provide them.")
        st.subheader("Five models on URL-only features")
        m = models_t.copy(); m["lo"], m["hi"] = m.F1 - m["F1 std"], m.F1 + m["F1 std"]
        base = alt.Chart(m).encode(y=alt.Y("Model:N", sort="-x", title=None))
        bar(base.mark_bar(color=TEAL).encode(x=alt.X("F1:Q", scale=alt.Scale(domain=[0.75, 0.95])), tooltip=["Model", alt.Tooltip("F1:Q", format=".4f")])
            + base.mark_errorbar(color=INK).encode(x="lo:Q", x2="hi:Q"))
        st.dataframe(models_t.round(4), width="stretch", hide_index=True)
        gap = models_t.F1[0] - models_t.F1[1]
        st.info(f"**{models_t.Model[0]}** leads by {gap:.4f} over {models_t.Model[1]}, but the spread between folds is "
                f"{models_t['F1 std'][0]:.4f}. Call it slightly better, not a clear win (black bars show the spread).")

# ------------------------------------------------------------------ final test
with tabs[4]:
    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("Confusion matrix")
        cmd = pd.DataFrame([("Legitimate", "Predicted legitimate", cm["legit_ok"]), ("Legitimate", "Predicted phishing", cm["legit_flagged"]),
                            ("Phishing", "Predicted legitimate", cm["phish_missed"]), ("Phishing", "Predicted phishing", cm["phish_caught"])],
                           columns=["True", "Predicted", "n"])
        h = alt.Chart(cmd).encode(x=alt.X("Predicted:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("True:N", title="True class"))
        bar(h.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(range=["#E4EBEF", TEAL]), legend=None))
            + h.mark_text(size=22, fontWeight="bold").encode(text="n:Q", color=alt.condition(alt.datum.n > 600, alt.value("white"), alt.value(INK))).properties(height=260))
    with right:
        st.subheader("Report")
        st.dataframe(report.loc[["Legitimate", "Phishing", "macro avg"], ["precision", "recall", "f1-score", "support"]].round(4), width="stretch")
        c = st.columns(2)
        c[0].metric("Your file" if TEST else "URL-only (our goal)", f"{S['test_accuracy']:.1%}", f"F1 {S['test_f1']:.3f}", delta_color="off")
        c[1].metric(*(("Notebook test (comparison)", f"{NB['test_accuracy']:.1%}", f"F1 {NB['test_f1']:.3f}") if TEST else ("All features (reference)", f"{S['ref_accuracy']:.1%}", f"F1 {S['ref_f1']:.3f}")), delta_color="off")
    st.subheader("Your predictions" if TEST else "Test-set predictions")
    only = st.radio("Show", ["Mistakes only", "All test URLs"], horizontal=True)
    p = preds[preds.label != preds.predicted] if only == "Mistakes only" else preds
    st.caption(f"{len(p):,} rows")
    st.dataframe(p, width="stretch", hide_index=True, height=320)

# ------------------------------------------------------------------ what the model uses
with tabs[5]:
    if TEST:
        test_importance()
    else:
        st.subheader("Most used features (permutation importance)")
        top = imp.head(12)
        bar(alt.Chart(top).mark_bar(color=TEAL).encode(y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("share:Q", axis=alt.Axis(format="%"), title="Share of total importance"),
            tooltip=["feature", alt.Tooltip("share:Q", format=".1%")]).properties(height=320))
        st.caption(f"Top feature {imp.share[0]:.1%}, top 3 {imp.share.head(3).sum():.1%}, top 5 {imp.share.head(5).sum():.1%}: spread out, not one shortcut.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Best single feature alone (one yes/no split)**")
            st.dataframe(single.round(4), width="stretch", hide_index=True)
            st.caption("Nothing near 0.99, so no single feature gives the answer away.")
        with c2:
            st.markdown("**Retrain without the top features**")
            bar(alt.Chart(remove).mark_bar(color=TEAL).encode(x=alt.X("Set:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("F1:Q", scale=alt.Scale(domain=[0.8, 0.92])), tooltip=["Set", alt.Tooltip("F1:Q", format=".4f")]).properties(height=220))
            st.caption("The score falls only a little, so the model does not depend on a few features.")

# ------------------------------------------------------------------ scoring tabs
NOMODEL = "Could not load model.joblib (often a scikit-learn version difference). Install the version used to build it, or retrain it."
with tabs[6]:
    if bundle is None:
        st.error(NOMODEL)
    else:
        url = st.text_input("Type or paste a URL", placeholder="https://example.com/login")
        if url.strip():
            X, p, p_adj = score([url], bundle, scheme, expected_rate)
            pa = float(p_adj[0]); v = verdict(pa, threshold, band)
            left, right = st.columns([1, 2])
            with left:
                (st.error if v.startswith("Likely phishing") else st.success if v.startswith("Likely legit") else st.warning)(f"**{v}**")
                st.metric("Phishing score", f"{pa:.1%}")
                st.progress(min(max(pa, 0.0), 1.0))
                st.caption(f"Threshold {threshold:.2f}, unsure band +/-{band:.2f}.")
            with right:
                up, down = explain(X, bundle)
                c1, c2 = st.columns(2)
                c1.markdown("**Pushing toward phishing**")
                c1.dataframe(up if len(up) else pd.DataFrame({"feature": ["(none)"]}), hide_index=True, width="stretch")
                c2.markdown("**Pushing toward legitimate**")
                c2.dataframe(down if len(down) else pd.DataFrame({"feature": ["(none)"]}), hide_index=True, width="stretch")
                st.caption("'push' = how much the score moves when that column is replaced by a typical value.")
            ref = bundle["reference"]
            for group, cols in GROUPS.items():
                with st.expander(group, expanded=(group == "Suspicious words")):
                    st.dataframe(pd.DataFrame({"column": cols, "this URL": [round(float(X[c].iloc[0]), 3) for c in cols],
                        "typical legitimate": [round(ref[c]["legit_mean"], 3) for c in cols],
                        "typical phishing": [round(ref[c]["phishing_mean"], 3) for c in cols]}), hide_index=True, width="stretch")
        else:
            st.info("Enter a URL above. The app never visits it; it only reads the text.")

with tabs[7]:
    if bundle is None:
        st.error(NOMODEL)
    else:
        st.markdown("Upload a CSV with a **url** column. Optional columns: **label** (`phishing` / `legitimate`, or 1 / 0) to measure accuracy, "
                    "and **scenario** to group the results. Change the settings in the sidebar and the results update.")
        st.markdown("For a *real-world* test, collect recent phishing URLs from PhishTank or OpenPhish and a varied set of real legitimate URLs. "
                    "**Never open phishing URLs in a browser.** Only paste them here as text.")
        up_file = st.file_uploader("CSV file", type="csv")
        if up_file is not None:
            up = pd.read_csv(up_file)
            up.columns = [c.strip().lower() for c in up.columns]
            if "url" not in up.columns:
                st.error("The file needs a column named 'url'.")
            else:
                up = up.dropna(subset=["url"]).drop_duplicates(subset="url")
                if "label" in up.columns:
                    up["label"] = up["label"].map(norm_label)
                    if up["label"].isna().any():
                        st.warning(f"{int(up['label'].isna().sum())} rows have a label I could not read and are scored without one.")
                out, X = run(up)
                if out["label"].notna().any() if "label" in out.columns else False:
                    set_active(f"uploaded file ({up_file.name})", up)
                else:
                    st.info("Add a **label** column (phishing / legitimate) and the other report tabs will update for your file too.")
                show_results(out, X, "upload")

with tabs[8]:
    if bundle is None:
        st.error(NOMODEL)
    else:
        st.warning("**Read this first.** These URLs are made up. The phishing ones follow patterns we *think* phishing URLs have, so a high score "
                   "does **not** prove real-world accuracy. Use this tab to check the pipeline and to find **which kinds of URL the model gets wrong**.")
        c1, c2 = st.columns(2)
        n_each = c1.slider("URLs per scenario", 5, 200, 40, 5)
        seed = c2.number_input("Random seed", 0, 9999, 7)
        st.caption(f"Legitimate scenarios: {', '.join(LEGIT_KINDS)}.  Phishing scenarios: {', '.join(PHISH_KINDS)}.")
        if st.button("Generate and test"):
            st.session_state["synthetic"] = generate(int(n_each), int(seed))
        if "synthetic" in st.session_state:
            syn = st.session_state["synthetic"]
            set_active(f"synthetic test (seed {int(seed)}, {len(syn)} URLs)", syn)
            out, X = run(syn)
            show_results(out, X, "synthetic")

# ------------------------------------------------------------------ limits
with tabs[9]:
    st.markdown(
        "- **Older, balanced data.** Collected in May 2020 and exactly 50/50. Real traffic is mostly legitimate and phishing tactics change, so real-world results will be lower.\n"
        "- **Possible collection bias.** The legitimate URLs probably lean toward well-known sites, so small legitimate sites may be flagged more often.\n"
        "- **Only URL features are usable from a typed link.** Page content and outside lookups lift the score by about 6 points, but need a page download or other services.\n"
        "- **Small model differences** (compare the gap with the fold spread) are described as \"slightly better\".\n"
        "- Educational tool, not a replacement for browser or email protection.")
