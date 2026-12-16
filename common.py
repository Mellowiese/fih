"""Shared loading/cleaning that mirrors the notebook (Steps 1-4)."""
import os
import pandas as pd
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "dataset_B_05_2020.csv")
EXTERNAL = ["whois_registered_domain", "domain_registration_length", "domain_age", "web_traffic", "dns_record",
            "google_index", "page_rank"]
CONTENT = ["nb_hyperlinks", "ratio_intHyperlinks", "ratio_extHyperlinks", "ratio_nullHyperlinks", "nb_extCSS",
           "ratio_intRedirection", "ratio_extRedirection", "ratio_intErrors", "ratio_extErrors", "login_form",
           "external_favicon", "links_in_tags", "submit_email", "ratio_intMedia", "ratio_extMedia", "sfh", "iframe",
           "popup_window", "safe_anchor", "onmouseover", "right_clic", "empty_title", "domain_in_title",
           "domain_with_copyright"]


def host_of(u):
    return urlparse(u if "://" in u else "http://" + u).netloc.lower()


def prepare(df):
    feats = [c for c in df.columns if c not in ("url", "status")]
    data = df.dropna().drop_duplicates(subset="url")
    data = data.drop_duplicates(subset=feats).reset_index(drop=True)
    y = (data["status"] == "phishing").astype(int)
    groups = data["url"].apply(host_of).str.replace(r"^www\d*\.", "", regex=True)
    X = data.drop(columns=["url", "status"])
    const = [c for c in X.columns if X[c].nunique() == 1]
    X = X.drop(columns=const)
    ext = [c for c in X.columns if c in EXTERNAL]
    con = [c for c in X.columns if c in CONTENT]
    url = [c for c in X.columns if c not in EXTERNAL and c not in CONTENT]
    return dict(data=data, X=X, y=y, groups=groups, const=const, ext=ext, con=con, url=url)
