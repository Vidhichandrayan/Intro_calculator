import re
import numpy as np
from rapidfuzz import fuzz
from nltk.sentiment import SentimentIntensityAnalyzer


# --------------------------------------------------
# UTILITIES
# --------------------------------------------------

def clean(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip())


def tokenize(text: str):
    return clean(text).lower().split()


# --------------------------------------------------
# 1. SALUTATION (0–5)
# --------------------------------------------------

def score_salutation(text):
    text_low = text.lower().strip()

    # Phrase-level greetings (exact)
    phrase_greetings = [
        "hello everyone",
        "hi everyone",
        "good morning",
        "good afternoon",
        "good evening",
        "morning everyone"
    ]

    for phrase in phrase_greetings:
        if phrase in text_low:
            return 4, f"Salutation detected: '{phrase}'"

    # Word-level greetings (whole word match)
    word_greetings = ["hello", "hi", "hey", "greetings", "namaste"]

    words = text_low.split()
    for w in words:
        if w in word_greetings:
            return 4, f"Salutation detected: '{w}'"

    # No greeting found
    return 0, "No salutation detected."


# --------------------------------------------------
# 2. KEYWORD PRESENCE (0–30)
# --------------------------------------------------

MUST = ["name", "age", "school", "class", "family", "hobby", "interest"]
GOOD = ["goal", "dream", "origin", "from", "fun", "unique", "strength", "achievement"]


def fuzzy_find(keywords, text):
    count = 0
    for k in keywords:
        if fuzz.partial_ratio(k.lower(), text.lower()) >= 80:
            count += 1
    return count


def score_keywords(text):
    must_found = fuzzy_find(MUST, text)
    good_found = fuzzy_find(GOOD, text)

    score = (must_found * 4) + (good_found * 2)
    if score > 30:
        score = 30

    return score, f"{must_found} must, {good_found} good"


# --------------------------------------------------
# 3. FLOW (0–5)
# --------------------------------------------------

def score_flow(text):
    text_low = text.lower()

    has_sal = any(s in text_low for s in ["hello", "hi ", "good ", "hey"])
    has_details = any(k in text_low for k in ["class", "study", "years old", "family", "school"])
    has_close = any(c in text_low for c in ["thank", "thanks"])

    parts = sum([has_sal, has_details, has_close])

    if parts == 3:
        return 5, "Flow is correct."
    if parts == 2:
        return 3, "Partial flow."
    return 1, "Flow needs improvement."


# --------------------------------------------------
# 4. SPEECH RATE WPM (0–10)
# --------------------------------------------------

def score_wpm(text):
    words = len(tokenize(text))
    wpm = int(words * 4)  # assume ~15 seconds input

    if wpm < 60:
        return 4, wpm
    if wpm < 90:
        return 6, wpm
    if wpm < 120:
        return 8, wpm
    return 10, wpm


# --------------------------------------------------
# 5. GRAMMAR PROXY (0–10)
# --------------------------------------------------

def score_grammar(text):
    words = tokenize(text)
    if not words:
        return 0, 0

    long_words = sum(1 for w in words if len(w) >= 6)
    proxy = long_words / len(words)

    if proxy >= 0.45:
        return 10, proxy
    if proxy >= 0.30:
        return 8, proxy
    if proxy >= 0.20:
        return 6, proxy
    if proxy >= 0.10:
        return 4, proxy
    return 2, proxy


# --------------------------------------------------
# 6. VOCAB RICHNESS (TTR) (0–10)
# --------------------------------------------------

def score_ttr(text):
    words = tokenize(text)
    if not words:
        return 0, 0

    ttr = len(set(words)) / len(words)

    if ttr >= 0.70:
        return 10, ttr
    if ttr >= 0.50:
        return 8, ttr
    if ttr >= 0.30:
        return 6, ttr
    return 4, ttr


# --------------------------------------------------
# 7. FILLER RATE (0–15)
# --------------------------------------------------

FILLERS = ["um", "uh", "like", "actually", "basically", "kinda", "sorta", "you know"]

def score_filler(text):
    words = tokenize(text)
    total = len(words)
    if total == 0:
        return 0, 0

    filler_count = sum(1 for w in words if w in FILLERS)
    rate = filler_count / total

    if rate == 0:
        return 15, rate
    if rate <= 0.02:
        return 12, rate
    if rate <= 0.05:
        return 8, rate
    if rate <= 0.10:
        return 5, rate
    return 2, rate


# --------------------------------------------------
# 8. SENTIMENT (0–15)
# --------------------------------------------------

sia = SentimentIntensityAnalyzer()

def score_sentiment(text):
    score = sia.polarity_scores(text)["compound"]

    if score >= 0.75:
        return 15, score
    if score >= 0.40:
        return 12, score
    if score >= 0.10:
        return 8, score
    if score >= 0.00:
        return 6, score
    return 2, score


# --------------------------------------------------
# MAIN COMPUTE FUNCTION
# --------------------------------------------------

def compute_scores(transcript, rubric_df=None, model=None, signal_weights=None):

    text = clean(transcript)
    results = []

    # 1. Salutation
    s1, fb1 = score_salutation(text)
    results.append({"criterion": "Salutation Level", "weight": 5, "score": s1, "feedback": fb1, "details": {}})

    # 2. Keyword Presence
    s2, fb2 = score_keywords(text)
    results.append({"criterion": "Key word Presence", "weight": 30, "score": s2, "feedback": fb2, "details": {}})

    # 3. Flow
    s3, fb3 = score_flow(text)
    results.append({"criterion": "Flow", "weight": 5, "score": s3, "feedback": fb3, "details": {}})

    # 4. WPM
    s4, wpm = score_wpm(text)
    results.append({"criterion": "Speech rate(words/minute)", "weight": 10, "score": s4, "feedback": f"WPM={wpm}", "details": {"wpm": wpm}})

    # 5. Grammar
    s5, proxy = score_grammar(text)
    results.append({"criterion": "Grammar errors count", "weight": 10, "score": s5, "feedback": f"proxy={proxy}", "details": {"proxy": proxy}})

    # 6. Vocabulary
    s6, ttrval = score_ttr(text)
    results.append({"criterion": "Vocabulary richness (MTLD/TTR)", "weight": 10, "score": s6, "feedback": f"TTR={ttrval}", "details": {"ttr": ttrval}})

    # 7. Filler Words
    s7, rate = score_filler(text)
    results.append({"criterion": "Filler Word Rate", "weight": 15, "score": s7, "feedback": f"{rate*100:.2f}% filler", "details": {"rate": rate}})

    # 8. Sentiment
    s8, comp = score_sentiment(text)
    results.append({"criterion": "Sentiment/positivity", "weight": 15, "score": s8, "feedback": f"compound={comp}", "details": {"compound": comp}})

    # Final score sum
    total_score = sum(r["score"] for r in results)

    return results, total_score
