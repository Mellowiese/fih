"""Synthetic URL generator for STRESS-TESTING the detector.

IMPORTANT: these URLs are made up by us. The phishing ones follow patterns *we* think phishing URLs have, so a
high score here does NOT prove real-world accuracy. Use this set to (1) check the pipeline works end to end and
(2) find which kinds of URL the model gets wrong. For real accuracy, test on real URLs (see README: PhishTank /
OpenPhish for phishing, a top-sites list such as Tranco for legitimate) using the app's CSV upload.
"""
import random
import pandas as pd

KNOWN = ["wikipedia.org", "github.com", "python.org", "mozilla.org", "nasa.gov", "who.int", "bbc.co.uk",
         "nytimes.com", "stackoverflow.com", "reddit.com", "amazon.com", "apple.com", "microsoft.com",
         "linkedin.com", "youtube.com", "imdb.com", "medium.com", "cloudflare.com", "inquirer.net",
         "rappler.com", "gmanetwork.com", "philstar.com", "mit.edu", "stanford.edu", "harvard.edu",
         "coursera.org", "khanacademy.org", "w3schools.com", "nature.com", "ieee.org", "arxiv.org",
         "kaggle.com", "dost.gov.ph", "up.edu.ph", "doh.gov.ph", "ateneo.edu", "dlsu.edu.ph"]
WORDS = ["santos", "garcia", "bright", "green", "river", "stone", "maple", "cloud", "pixel", "lunar", "amber",
         "cedar", "delta", "orbit", "north", "metro", "island", "coastal", "family", "prime", "swift", "urban",
         "happy", "golden", "silver", "royal", "tropic", "harbor", "summit", "willow"]
BUSINESS = ["bakery", "dental", "realty", "travel", "studio", "printing", "clinic", "hardware", "salon", "tutorial"]
PLACES = ["manila", "cebu", "davao", "makati", "quezon", "london", "sydney", "toronto"]
SLUG = ["how-to-learn-python", "best-laptops-2024", "annual-report", "contact-us", "about", "news", "pricing",
        "getting-started", "release-notes", "product-item-42", "careers", "faq", "privacy-policy", "events"]
BRANDS = ["paypal", "netflix", "microsoft", "apple", "amazon", "gcash", "facebook", "dropbox", "dhl", "bdo"]
KW = ["login", "secure", "verify", "account", "update", "signin", "support", "billing", "confirm", "wallet"]
BAD_TLDS = ["top", "xyz", "tk", "ml", "ga", "club", "online", "work", "link", "icu", "website"]
SUBS = ["blog", "shop", "mail", "docs", "support", "portal", "app", "help", "news"]


def _hex(r, n): return "".join(r.choice("0123456789abcdef") for _ in range(n))
def _slug(r, n=6): return "".join(r.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))


def _legit(r, kind):
    site = r.choice(KNOWN)
    if kind == "popular homepage":
        return f"https://www.{site}/"
    if kind == "deep link on a known site":
        path = r.choice([f"wiki/{r.choice(SLUG).title()}", f"questions/{r.randint(100000, 9999999)}/{r.choice(SLUG)}",
                         f"{r.choice(WORDS)}/{r.choice(WORDS)}-{r.choice(WORDS)}/issues/{r.randint(1, 900)}",
                         f"articles/2024/{r.randint(1, 12):02d}/{r.choice(SLUG)}.html", f"docs/3/library/{r.choice(WORDS)}.html"])
        return f"https://{site}/{path}"
    if kind == "small business site":
        name = r.choice([f"{r.choice(WORDS)}-{r.choice(BUSINESS)}-{r.choice(PLACES)}",
                         f"{r.choice(WORDS)}{r.randint(2, 99)}{r.choice(BUSINESS)}", f"{r.choice(WORDS)}{r.choice(BUSINESS)}"])
        tld = r.choice(["com", "com", "ph", "co.uk", "com.au", "net", "org"])
        return f"{r.choice(['http', 'https'])}://{name}.{tld}/{r.choice(['', 'about', 'contact-us', 'products/item-' + str(r.randint(1, 99))])}"
    if kind == "subdomain service":
        return f"https://{r.choice(SUBS)}.{site}/{r.choice(SLUG)}"
    if kind == "tracking link":
        return (f"https://www.{site}/{r.choice(SLUG)}?id={r.randint(1000, 99999)}&utm_source=newsletter"
                f"&utm_medium=email&utm_campaign={r.choice(WORDS)}-{r.randint(1, 50)}")
    raise ValueError(kind)


def _phish(r, kind):
    if kind == "typical phishing":
        return (f"http://{r.choice(KW)}-{r.choice(KW)}-{r.choice(WORDS)}.{r.choice(BAD_TLDS)}/"
                f"{r.choice(['wp-includes', 'wp-content', 'includes', 'admin'])}/{r.choice(KW)}.php?id={r.randint(1000, 999999)}")
    if kind == "brand in subdomain or path":
        b = r.choice(BRANDS)
        return r.choice([f"http://{b}.com.{r.choice(KW)}-{r.choice(WORDS)}.{r.choice(BAD_TLDS)}/signin",
                         f"https://secure.{b}.{r.choice(WORDS)}{r.randint(10, 99)}.{r.choice(BAD_TLDS)}/{r.choice(KW)}",
                         f"http://www.{r.choice(WORDS)}{r.choice(WORDS)}.com/{b}/{r.choice(KW)}/index.html"])
    if kind == "ip address host":
        ip = ".".join(str(r.randint(11, 223)) for _ in range(4))
        return f"http://{ip}/{r.choice(BRANDS)}/{r.choice(KW)}.php"
    if kind == "hash or token url":
        return f"http://{r.choice(WORDS)}{r.randint(10, 999)}.{r.choice(BAD_TLDS)}/{_hex(r, 32)}/index.php?cmd=_update&dispatch={_hex(r, 20)}"
    if kind == "url shortener":
        return f"http://{r.choice(['bit.ly', 'tinyurl.com', 'goo.gl', 'ow.ly'])}/{_slug(r, 7)}"
    if kind == "typosquat":
        b = r.choice(["paypa1", "micr0soft", "faceb00k", "amaz0n", "netfl1x", "gcasch", "app1e"])
        return f"http://{b}-{r.choice(KW)}.{r.choice(['com', 'net', 'info', 'top'])}/{r.choice(KW)}"
    if kind == "hard: clean-looking domain":
        return f"https://www.{r.choice(WORDS)}{r.choice(WORDS)}.com/{r.choice(['account', 'secure', 'portal'])}/{r.choice(['login', 'verify'])}"
    raise ValueError(kind)


LEGIT_KINDS = ["popular homepage", "deep link on a known site", "small business site", "subdomain service", "tracking link"]
PHISH_KINDS = ["typical phishing", "brand in subdomain or path", "ip address host", "hash or token url",
               "url shortener", "typosquat", "hard: clean-looking domain"]


def generate(n_per_scenario=30, seed=7):
    r = random.Random(seed)
    rows = []
    for k in LEGIT_KINDS:
        rows += [{"url": _legit(r, k), "label": "legitimate", "scenario": k} for _ in range(n_per_scenario)]
    for k in PHISH_KINDS:
        rows += [{"url": _phish(r, k), "label": "phishing", "scenario": k} for _ in range(n_per_scenario)]
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    print(generate(3).to_string())
