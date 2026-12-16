"""URL feature extractor for the phishing detector.

Turns a typed URL into the numeric columns the model reads. It only looks at the URL text,
no page download and no outside lookups. Each feature follows the definition used by the
Hannousse & Yahiouche dataset; fidelity is measured in validate_features.py.
"""
import re
from urllib.parse import urlparse
import tldextract

_TLD = tldextract.TLDExtract(suffix_list_urls=())          # offline: uses the bundled suffix list

HINTS = ["wp", "login", "includes", "admin", "content", "site", "images", "js", "alibaba",
         "css", "myaccount", "dropbox", "themes", "plugins", "signin", "view"]
SPLIT = r"[-./?=@&%:_]"                                     # characters that separate "words" in a URL

SHORTENERS = ["bit.ly", "goo.gl", "shorte.st", "go2l.ink", "x.co", "ow.ly", "t.co", "tinyurl", "tr.im", "is.gd",
              "cli.gs", "yfrog.com", "migre.me", "ff.im", "tiny.cc", "url4.eu", "twit.ac", "su.pr", "twurl.nl",
              "snipurl.com", "short.to", "budurl.com", "ping.fm", "post.ly", "just.as", "bkite.com", "snipr.com",
              "fic.kr", "loopt.us", "doiop.com", "short.ie", "kl.am", "wp.me", "rubyurl.com", "om.ly", "to.ly",
              "bit.do", "lnkd.in", "db.tt", "qr.ae", "adf.ly", "bitly.com", "cur.lv", "ity.im", "q.gs", "po.st",
              "bc.vc", "twitthis.com", "u.to", "j.mp", "buzurl.com", "cutt.us", "u.bb", "yourls.org",
              "prettylinkpro.com", "scrnch.me", "filoops.info", "vzturl.com", "qr.net", "1url.com", "tweez.me",
              "v.gd", "link.zip.net"]
SUSPICIOUS_TLDS = ["asia", "audio", "bj", "club", "exposed", "ga", "icu", "link", "media", "ml", "online",
                   "party", "review", "tk", "top", "website", "work", "xyz", "fit", "gp", "date", "wang", "men",
                   "click", "country", "stream", "download", "xin", "racing", "jetzt", "win", "bid", "trade",
                   "accountant", "science", "loan", "faith", "cricket", "zip", "gq"]   # read off the dataset + original list
BRANDS = ["google", "facebook", "paypal", "apple", "microsoft", "amazon", "netflix", "instagram", "twitter",
          "linkedin", "dropbox", "adobe", "ebay", "yahoo", "whatsapp", "outlook", "office", "icloud",
          "chase", "wellsfargo", "bankofamerica", "citibank", "hsbc", "dhl", "fedex", "ups", "usps",
          "alibaba", "walmart", "steam", "spotify", "docusign", "binance", "coinbase", "gcash", "bdo",
          "bpi", "metrobank", "landbank", "paymaya", "shopee", "lazada"]


def _words(text):
    return [w for w in re.split(SPLIT, text) if w]


def _stats(words):
    if not words:
        return 0, 0, 0.0
    lens = [len(w) for w in words]
    return min(lens), max(lens), sum(lens) / len(lens)


def _char_repeat(words):
    """Count windows of 2, 3, 4 and 5 identical characters inside the words."""
    total = 0
    for w in words:
        for size in (2, 3, 4, 5):
            for i in range(len(w) - size + 1):
                if len(set(w[i:i + size])) == 1:
                    total += 1
    return total


def extract_features(url, default_scheme="https"):
    """Return all 56 URL features. If the typed URL has no scheme, `default_scheme` is assumed
    (the dataset's URLs always have one, and https_token depends on it)."""
    url = str(url).strip()
    full = url if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url) else default_scheme + "://" + url
    try:
        p = urlparse(full)
        host = (p.hostname or "").lower()
        port = p.port
    except ValueError:
        p = urlparse("http://invalid"); host = ""; port = None
    path = p.path or ""
    after_host = full.split(p.netloc, 1)[1] if p.netloc and p.netloc in full else path   # path + query + fragment
    parts = _TLD(host) if host else _TLD("")
    sub, dom, suf = parts.subdomain.lower(), parts.domain.lower(), parts.suffix.lower()
    tld = suf.split(".")[-1] if suf else ""

    low = full.lower()
    digits_url = sum(c.isdigit() for c in full)
    digits_host = sum(c.isdigit() for c in host)
    # the dataset builds "words" from the domain, subdomain and path only (no scheme, no domain ending, no query)
    w_dom, w_sub, w_path = _words(dom), _words(sub), _words(after_host.lower())
    w_host = w_dom + w_sub
    w_raw = w_dom + w_path + w_sub
    s_raw, l_raw, a_raw = _stats(w_raw)
    s_host, l_host, a_host = _stats(w_host)
    s_path, l_path, a_path = _stats(w_path)

    # the dataset's "ip" flag is 1 when the URL has an IPv4 address OR any run of 7+ hex characters (hash-like tokens)
    is_ip = int(bool(re.search(r"(\d{1,3}\.){3}\d{1,3}", full)) or bool(re.search(r"[0-9a-fA-F]{7,}", full)))

    return {
        "length_url": len(full),
        "length_hostname": len(host),
        "ip": is_ip,
        "nb_dots": full.count("."),
        "nb_hyphens": full.count("-"),
        "nb_at": full.count("@"),
        "nb_qm": full.count("?"),
        "nb_and": full.count("&"),
        "nb_or": full.count("|"),
        "nb_eq": full.count("="),
        "nb_underscore": full.count("_"),
        "nb_tilde": full.count("~"),
        "nb_percent": full.count("%"),
        "nb_slash": full.count("/"),
        "nb_star": full.count("*"),
        "nb_colon": full.count(":"),
        "nb_comma": full.count(","),
        "nb_semicolumn": full.count(";"),
        "nb_dollar": full.count("$"),
        "nb_space": full.count(" ") + full.count("%20"),
        "nb_www": sum(w.count("www") for w in w_raw),
        "nb_com": sum(w.count("com") for w in w_raw),
        "nb_dslash": int(full.rfind("//") > 7),
        "http_in_path": after_host.lower().count("http"),
        "https_token": 0 if p.scheme == "https" else 1,
        "ratio_digits_url": digits_url / len(full) if full else 0.0,
        "ratio_digits_host": digits_host / len(host) if host else 0.0,
        "punycode": int("xn--" in low),
        "port": int(port is not None and port not in (80, 443)),
        "tld_in_path": int(tld in after_host.lower()),
        "tld_in_subdomain": int(tld in sub),
        "abnormal_subdomain": int(bool(re.search(r"(http[s]?://(w[w]?|\d))([w]?(\d|-))", low))),
        "nb_subdomains": 1 if full.count(".") <= 1 else (2 if full.count(".") == 2 else 3),
        "prefix_suffix": int(bool(re.search(r"https?://[^\-]+-[^\-]+/", full))),
        "random_domain": 0,                                  # needs a word-list model; handled in validation
        "shortening_service": int(any(s in low for s in SHORTENERS)),
        "path_extension": int(path.lower().endswith((".txt", ".exe"))),
        "nb_redirection": full.count("//") - 1 if full.count("//") > 1 else 0,
        "nb_external_redirection": 0,
        "length_words_raw": len(w_raw),
        "char_repeat": _char_repeat(w_raw),
        "shortest_words_raw": s_raw, "shortest_word_host": s_host, "shortest_word_path": s_path,
        "longest_words_raw": l_raw, "longest_word_host": l_host, "longest_word_path": l_path,
        "avg_words_raw": a_raw, "avg_word_host": a_host, "avg_word_path": a_path,
        "phish_hints": sum(low.count(h) for h in HINTS),
        "domain_in_brand": int(dom in BRANDS),
        "brand_in_subdomain": int(any(b in sub for b in BRANDS)),
        "brand_in_path": int(any(b in path.lower() for b in BRANDS)),
        "suspecious_tld": int(tld in SUSPICIOUS_TLDS),
        "statistical_report": 0,
    }
