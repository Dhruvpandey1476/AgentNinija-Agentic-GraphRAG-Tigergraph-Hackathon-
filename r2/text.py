"""Text normalisation shared by ingestion, graph keys and the agent's tools.

Everything that compares names (event names, athletes, films, people) goes
through the same functions, so a key computed at load time always matches the
key computed from a question at answer time.
"""
import re
import unicodedata

_UNITS = [
    (r"\bkilomet(?:re|er)s?\b", "km"),
    (r"\bmet(?:re|er)s?\b", "m"),
    (r"\bkilograms?\b", "kg"),
    (r"\bmiles?\b", "mile"),
]
_GENDER = [
    (r"\bwomen'?s?\b", "women"),
    (r"\bwoman'?s?\b", "women"),
    (r"\bladies'?\b", "women"),
    (r"\bmen'?s?\b", "men"),
    (r"\bman'?s?\b", "men"),
]


def fold(s: str) -> str:
    """Lowercase and strip diacritics: 'Bjørndalen' -> 'bjorndalen'."""
    if not s:
        return ""
    s = s.replace("ø", "o").replace("Ø", "O").replace("ł", "l").replace("Ł", "L")
    s = s.replace("æ", "ae").replace("Æ", "AE").replace("ß", "ss").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower()


def name_key(s: str) -> str:
    """Key for a person or title: folded, punctuation dropped, single spaces."""
    s = fold(s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def compact_key(s: str) -> str:
    """Name key with no spaces at all. Team medal strings in the corpus are
    concatenated without separators ('Martin FourcadeSimon Desthieux'), so
    membership is tested on this form."""
    return name_key(s).replace(" ", "")


def event_tokens(s: str) -> list:
    """Canonical token list for an event name.

    "Women's 10 metre air pistol" and "women's 10 m air pistol" both become
    ['women', '10', 'm', 'air', 'pistol']. Gender words become exact tokens,
    so 'men' can never match inside 'women'.
    """
    s = fold(s)
    s = s.replace("×", " x ").replace("–", " ").replace("—", " ").replace("-", " ")
    s = s.replace("’", "'")
    for pat, rep in _GENDER:
        s = re.sub(pat, rep, s)
    for pat, rep in _UNITS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"(\d)\s*(km|m|kg)\b", r"\1 \2", s)
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)          # 10,000 -> 10000
    s = re.sub(r"[^a-z0-9+.]+", " ", s)
    toks = []
    for t in s.split():
        t = t.strip(".")
        if t:
            toks.append(t)
    return toks


def event_key(s: str) -> str:
    return " ".join(event_tokens(s))


STOPWORDS = set("""
a an the of and or in on at to for from by with as is was were be been being are this that these those it its
which who whom whose what when where why how did does do done has have had not no nor but if then than so such
there their they them he she his her him i you we our your into over after before about between during each
also any all more most other some only same both can could would should will may might must
according corpus give list name named tell olympic olympics games
""".split())


def search_tokens(s: str) -> list:
    """Tokens for the full-text index (and for queries against it)."""
    s = fold(s)
    s = s.replace("×", " x ")
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    out = []
    for t in s.split():
        if t in STOPWORDS or len(t) > 40:
            continue
        if len(t) == 1 and not t.isdigit():
            continue
        if t.endswith("s") and len(t) > 4 and not t.endswith("ss"):
            t = t[:-1]                                   # crude plural fold
        out.append(t)
    return out


MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
