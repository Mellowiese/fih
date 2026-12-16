import json, os
import numpy as np, pandas as pd, joblib
from features import extract_features

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = {
    "Length and size": ["length_url", "length_hostname", "length_words_raw", "shortest_words_raw", "longest_words_raw",
                        "avg_words_raw", "shortest_word_host", "longest_word_host", "avg_word_host",
                        "shortest_word_path", "longest_word_path", "avg_word_path"],
    "Special characters": ["nb_dots", "nb_hyphens", "nb_at", "nb_qm", "nb_and", "nb_eq", "nb_underscore", "nb_tilde",
                           "nb_percent", "nb_slash", "nb_star", "nb_colon", "nb_comma", "nb_semicolumn", "nb_dollar", "nb_space"],
    "Digits and repeats": ["ratio_digits_url", "ratio_digits_host", "char_repeat"],
    "Domain and URL tricks": ["ip", "nb_com", "nb_dslash", "http_in_path", "https_token", "punycode", "port",
                              "tld_in_path", "tld_in_subdomain", "abnormal_subdomain", "nb_subdomains",
                              "prefix_suffix", "shortening_service", "path_extension", "suspecious_tld"],
    "Suspicious words": ["phish_hints"],
}


def load_bundle():
    return joblib.load(os.path.join(HERE, "model.joblib"))


def load_metrics():
    with open(os.path.join(HERE, "metrics.json")) as f:
        return json.load(f)


def adjust_prior(p, expected_rate, train_rate):
    """Re-weight probabilities from the training mix (about 49% phishing) to a different phishing rate."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * (expected_rate / (1 - expected_rate)) / (train_rate / (1 - train_rate))
    return odds / (1 + odds)


def feature_table(urls, bundle, scheme="https"):
    """URL text -> one row per URL with the model's feature columns."""
    rows = [extract_features(u, default_scheme=scheme) for u in urls]
    return pd.DataFrame(rows)[bundle["features"]]


def score(urls, bundle, scheme="https", expected_rate=None):
    X = feature_table(urls, bundle, scheme)
    p = bundle["model"].predict_proba(X)[:, 1]
    p_adj = adjust_prior(p, expected_rate, bundle["train_prior"]) if expected_rate else p
    return X, p, p_adj


def verdict(p, threshold=0.5, band=0.15):
    if p >= threshold + band: return "Likely phishing"
    if p <= threshold - band: return "Likely legitimate"
    return "Unsure - check manually"


def explain(X_row, bundle, top=6):
    """Which features pushed this URL's score? Replace each feature by the training median and see how the score moves."""
    model, feats, ref = bundle["model"], bundle["features"], bundle["reference"]
    base = model.predict_proba(X_row[feats])[0, 1]
    out = []
    for f in feats:
        alt = X_row[feats].copy()
        alt[f] = ref[f]["median"]
        out.append((f, float(X_row[f].iloc[0]), base - model.predict_proba(alt)[0, 1]))
    df = pd.DataFrame(out, columns=["feature", "value", "push"])
    df["push"] = df["push"].round(3)
    return (df[df.push > 0].sort_values("push", ascending=False).head(top),
            df[df.push < 0].sort_values("push").head(top))
