"""Text preprocessing for SignalLens.

The exact same ``clean_text`` function is used during training and during
live prediction.  That train/serve consistency is essential: if the two
paths cleaned text differently, the TF-IDF vocabulary would not match the
words seen at prediction time and accuracy would silently collapse.

No NLTK corpus download is required at runtime.  The English stop-word
list is embedded below and ``PorterStemmer`` is a pure algorithm, so the
app works on a fresh machine (and offline) after ``pip install``.
"""

from __future__ import annotations

import re
import unicodedata

from nltk.stem import PorterStemmer

# NLTK English stop words (embedded so no corpus download is needed).
STOP_WORDS: frozenset[str] = frozenset(
    """
    i me my myself we our ours ourselves you you're you've you'll you'd your
    yours yourself yourselves he him his himself she she's her hers herself
    it it's its itself they them their theirs themselves what which who whom
    this that that'll these those am is are was were be been being have has
    had having do does did doing a an the and but if or because as until
    while of at by for with about against between into through during before
    after above below to from up down in out on off over under again further
    then once here there when where why how all any both each few more most
    other some such no nor not only own same so than too very s t can will
    just don don't should should've now d ll m o re ve y ain aren aren't
    couldn couldn't didn doesn't hadn hadn't hasn hasn't haven haven't isn
    isn't ma mightn mightn't mustn mustn't needn needn't shan shan't shouldn
    shouldn't wasn wasn't weren weren't won won't wouldn wouldn't
    """.split()
)

_stemmer = PorterStemmer()

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_SENTENCE_RE = re.compile(r"[.!?।۔]+")


def clean_text(text: object) -> str:
    """Return the cleaned, stemmed form of ``text``.

    Steps: unicode normalisation, lower-casing, URL / e-mail / HTML
    removal, punctuation and digit removal, tokenisation, stop-word
    removal, then Porter stemming (``running``/``runs`` -> ``run``).
    """
    if text is None:
        return ""
    value = unicodedata.normalize("NFKD", str(text))
    value = value.encode("ascii", "ignore").decode("ascii").lower()
    value = _URL_RE.sub(" ", value)
    value = _EMAIL_RE.sub(" ", value)
    value = _HTML_RE.sub(" ", value)

    tokens: list[str] = []
    for token in _TOKEN_RE.findall(value):
        token = token.strip("'")
        if len(token) < 3 or token in STOP_WORDS:
            continue
        tokens.append(_stemmer.stem(token))
    return " ".join(tokens)


def display_term_map(text: object) -> dict[str, str]:
    """Map each stem back to the most common original word in ``text``.

    Explanations must show words the user recognises ("president"),
    not Porter stems ("presid").  The model still sees stems; only the
    display label changes.
    """
    from collections import Counter

    if text is None:
        return {}
    value = unicodedata.normalize("NFKD", str(text))
    value = value.encode("ascii", "ignore").decode("ascii").lower()
    value = _URL_RE.sub(" ", value)
    value = _EMAIL_RE.sub(" ", value)
    value = _HTML_RE.sub(" ", value)
    counts: dict[str, Counter] = {}
    for token in _TOKEN_RE.findall(value):
        token = token.strip("'")
        if len(token) < 3 or token in STOP_WORDS:
            continue
        counts.setdefault(_stemmer.stem(token), Counter())[token] += 1
    return {stem: counter.most_common(1)[0][0] for stem, counter in counts.items()}


def combine_headline_and_body(headline: object, body: object) -> str:
    """Join headline + article body.

    The headline is repeated once because it carries a strong topical
    signal but would otherwise be drowned out by a long article body.
    Training and prediction both use this helper.
    """
    head = "" if headline is None else str(headline).strip()
    text = "" if body is None else str(body).strip()
    if head and text:
        return f"{head}. {head}. {text}"
    return head or text


def text_statistics(text: str) -> dict[str, float | int]:
    """Descriptive writing-style statistics shown in the UI.

    These are *not* model features; they help the reader judge the
    article (for example, heavy capitalisation or exclamation use).
    """
    words = [t for t in re.split(r"\s+", (text or "").strip()) if any(c.isalpha() for c in t)] if (text or "").strip() else []
    sentences = [s for s in _SENTENCE_RE.split(text or "") if s.strip()]
    letters = [c for c in (text or "") if c.isalpha()]
    uppercase = [c for c in letters if c.isupper()]

    word_count = len(words)
    sentence_count = max(len(sentences), 1) if word_count else 0
    return {
        "word_count": word_count,
        "character_count": len(text or ""),
        "sentence_count": sentence_count,
        "average_sentence_length": round(word_count / sentence_count, 1)
        if sentence_count
        else 0.0,
        "unique_word_ratio": round(len({w.lower() for w in words}) / word_count, 3)
        if word_count
        else 0.0,
        "uppercase_ratio": round(len(uppercase) / len(letters), 3) if letters else 0.0,
        "exclamation_count": (text or "").count("!"),
        "question_count": (text or "").count("?"),
    }


# ----------------------------------------------------------------------
# Multilingual support (Urdu / Punjabi-Gurmukhi)
# ----------------------------------------------------------------------
LANGUAGES: dict[str, dict[str, str]] = {
    "en": {"name": "English", "script": "Latin", "native_name": "English"},
    "ur": {"name": "Urdu", "script": "Arabic (Nastaliq)", "native_name": "Urdu"},
    "pa": {"name": "Punjabi", "script": "Gurmukhi", "native_name": "Punjabi"},
}

_SCRIPT_RANGES = {
    "ur": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
           (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    # Unsupported script is counted only so it can be refused cleanly
    # without naming it or echoing its words back on screen.
    "xx": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "pa": ((0x0A00, 0x0A7F),),
    "en": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
}

# Small, safe stop-word lists (function words only).  Content words are
# never removed, so the signal words shown to the user stay meaningful.
LANGUAGE_STOP_WORDS: dict[str, frozenset[str]] = {
    "ur": frozenset("کا کی کے کو میں نے سے پر اور بھی ہے ہیں تھا تھی تھے یہ وہ اس ان ایک نہ نہیں جو کہ جب تک بعد پہلے لیے ساتھ بغیر اپنے اپنی اپنا ہو ہوں گا گی گے رہا رہی رہے کر کیا کریں".split()),
    "pa": frozenset("\u0a26\u0a3e \u0a26\u0a40 \u0a26\u0a47 \u0a28\u0a42\u0a70 \u0a35\u0a3f\u0a71\u0a1a \u0a28\u0a47 \u0a24\u0a4b\u0a02 \u0a24\u0a47 \u0a05\u0a24\u0a47 \u0a35\u0a40 \u0a39\u0a48 \u0a39\u0a28 \u0a38\u0a40 \u0a07\u0a39 \u0a09\u0a39 \u0a07\u0a38 \u0a07\u0a28\u0a4d\u0a39\u0a3e\u0a02 \u0a07\u0a71\u0a15 \u0a28\u0a3e \u0a28\u0a39\u0a40\u0a02 \u0a1c\u0a4b \u0a15\u0a3f \u0a1c\u0a26\u0a4b\u0a02 \u0a24\u0a71\u0a15 \u0a2c\u0a3e\u0a05\u0a26 \u0a2a\u0a39\u0a3f\u0a32\u0a3e\u0a02 \u0a32\u0a08 \u0a28\u0a3e\u0a32 \u0a2c\u0a3f\u0a28\u0a3e\u0a02 \u0a06\u0a2a\u0a23\u0a47 \u0a06\u0a2a\u0a23\u0a40 \u0a06\u0a2a\u0a23\u0a3e \u0a39\u0a4b \u0a39\u0a3e\u0a02 \u0a17\u0a3e \u0a17\u0a40 \u0a17\u0a47 \u0a30\u0a3f\u0a39\u0a3e \u0a30\u0a39\u0a40 \u0a30\u0a39\u0a47 \u0a15\u0a30 \u0a15\u0a40 \u0a15\u0a30\u0a4b".split()),
}

# Roman Urdu is NOT supported in this build.  These very common Roman
# Urdu function words let us say so honestly instead of silently sending
# the text to the English model.
_ROMAN_URDU_MARKERS = frozenset(
    "hai hain mein ne ka ki ke ko aur bhi nahi kya ye woh wo se par bhi "
    "tha thi thay hoga hogi kar kiya gaya gayi raha rahi apna apni apne "
    "is us in un ek do teen bahut bohat zyada kam kab jab tab phir lekin "
    "magar kyun kyon kaise kahan kidhar idhar udhar".split()
)
_ENGLISH_MARKERS = frozenset(
    "the and of to in is was were are be been has have had will would "
    "said says according government minister president people year years".split()
)


def script_counts(text: object) -> dict[str, int]:
    counts = {code: 0 for code in _SCRIPT_RANGES}
    for char in str(text or ""):
        point = ord(char)
        for code, ranges in _SCRIPT_RANGES.items():
            if any(start <= point <= end for start, end in ranges):
                counts[code] += 1
                break
    return counts


def detect_language(text: object) -> dict:
    """Detect the dominant supported language/script of ``text``.

    Returns code/name/script plus the share of letters in that script
    and whether the text looks mixed-language.  Latin text that looks
    like Roman Urdu is flagged (``roman_urdu_likely``) so the caller can
    refuse it honestly instead of routing it to English.
    """
    value = str(text or "")
    counts = script_counts(value)
    total = sum(counts.values())
    if total == 0:
        return {"code": "en", **LANGUAGES["en"], "script_share": 0.0,
                "mixed": False, "roman_urdu_likely": False,
                "unsupported_count": 0, "unsupported_share": 0.0,
                "counts": counts}
    code = max(counts, key=lambda c: counts[c])
    share = counts[code] / total
    second = sorted(counts.values(), reverse=True)[1] / total
    roman_urdu = False
    if code == "en":
        words = [w.strip("'").lower() for w in _TOKEN_RE.findall(value.lower())]
        if len(words) >= 8:
            urdu_hits = sum(w in _ROMAN_URDU_MARKERS for w in words)
            english_hits = sum(w in _ENGLISH_MARKERS for w in words)
            roman_urdu = urdu_hits >= 4 and urdu_hits > english_hits * 2
    info = LANGUAGES.get(code, {"name": "Unsupported language",
                                 "script": "Unsupported script",
                                 "native_name": ""})
    return {
        "code": code,
        **info,
        "script_share": round(share, 3),
        "mixed": bool(second >= 0.20),
        "roman_urdu_likely": roman_urdu,
        "unsupported_count": counts.get("xx", 0),
        "unsupported_share": round(counts.get("xx", 0) / total, 3),
        "counts": counts,
    }


def _unicode_tokens(text: str) -> list[str]:
    """Whitespace tokens with punctuation/symbols/digits removed.

    Combining marks (Urdu diacritics, Gurmukhi matras) stay
    attached to their base letter, unlike a ``\\w`` regex split.
    """
    value = unicodedata.normalize("NFC", text)
    value = _URL_RE.sub(" ", value)
    value = _EMAIL_RE.sub(" ", value)
    value = _HTML_RE.sub(" ", value)
    chars = []
    for char in value:
        category = unicodedata.category(char)
        if category.startswith(("P", "S")) or category == "Nd":
            chars.append(" ")
        else:
            chars.append(char)
    return [t.strip("\u200c\u200d") for t in "".join(chars).split() if t.strip("\u200c\u200d")]


def clean_text_language(text: object, language_code: str) -> str:
    """Language-aware cleaning; same path in training and prediction."""
    if language_code == "en":
        return clean_text(text)
    if text is None:
        return ""
    stop = LANGUAGE_STOP_WORDS.get(language_code, frozenset())
    tokens = []
    for token in _unicode_tokens(str(text)):
        token = token.lower()
        # Keep tokens that contain at least one letter of any script;
        # drop one-character fragments and function words.
        if len(token) < 2 or token in stop:
            continue
        if not any(unicodedata.category(c).startswith("L") for c in token):
            continue
        tokens.append(token)
    return " ".join(tokens)
