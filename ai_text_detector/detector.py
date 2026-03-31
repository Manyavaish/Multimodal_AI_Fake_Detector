from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from joblib import load


WORD_RE = re.compile(r"\b[\w']+\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml_model.joblib"
MODEL_CACHE = None

COMMON_TRANSITIONS = {
    "however",
    "moreover",
    "therefore",
    "furthermore",
    "additionally",
    "overall",
    "consequently",
    "meanwhile",
    "notably",
    "specifically",
    "ultimately",
    "essentially",
    "indeed",
}

GENERIC_PHRASES = {
    "wide range of",
    "in modern society",
    "across multiple",
    "it is likely that",
    "continues to be",
    "overall impact",
    "plays a crucial role",
    "in today's world",
    "both innovative and complex",
    "in a variety of",
    "as technology evolves",
    "in daily life",
}

ABSTRACT_WORDS = {
    "society",
    "benefits",
    "efficiency",
    "decision",
    "productivity",
    "industries",
    "platforms",
    "processes",
    "impact",
    "future",
    "innovation",
    "technology",
    "experience",
    "experiences",
    "multiple",
    "significant",
    "complex",
    "integrated",
    "variety",
    "solution",
    "solutions",
}

PERSONAL_MARKERS = {
    "i",
    "me",
    "my",
    "mine",
    "we",
    "our",
    "ours",
    "yesterday",
    "today",
    "tonight",
    "morning",
    "evening",
    "bus",
    "street",
    "room",
    "friend",
    "home",
    "shop",
    "tea",
    "walked",
    "missed",
}


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def split_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    chunks = [part.strip() for part in SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    return chunks or ([text.strip()] if text.strip() else [])


def split_paragraphs(text: str) -> list[str]:
    return [part.strip() for part in PARAGRAPH_SPLIT_RE.split(text.strip()) if part.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std_dev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def get_ml_model():
    global MODEL_CACHE
    if MODEL_CACHE is None and MODEL_PATH.exists():
        MODEL_CACHE = load(MODEL_PATH)
    return MODEL_CACHE


def heuristic_score(text: str) -> tuple[float, dict, list[str]]:
    cleaned = text.strip()
    words = split_words(cleaned)
    sentences = split_sentences(cleaned)
    paragraphs = split_paragraphs(cleaned)

    sentence_lengths = [len(split_words(sentence)) for sentence in sentences if sentence]
    paragraph_lengths = [len(split_words(paragraph)) for paragraph in paragraphs if paragraph]
    unique_words = len(set(words))
    lexical_diversity = unique_words / len(words)
    sentence_variation = std_dev(sentence_lengths) / max(mean(sentence_lengths), 1.0)
    paragraph_variation = std_dev(paragraph_lengths) / max(mean(paragraph_lengths), 1.0) if paragraph_lengths else 0.0

    bigrams = list(zip(words, words[1:]))
    repeated_bigrams = 1 - (len(set(bigrams)) / max(len(bigrams), 1))
    repeated_words = sum(count - 1 for count in Counter(words).values() if count > 1) / len(words)

    punctuation_count = sum(1 for char in cleaned if char in ",;:!?")
    punctuation_density = punctuation_count / max(len(words), 1)

    transition_count = sum(1 for word in words if word in COMMON_TRANSITIONS)
    transition_ratio = transition_count / len(words)

    avg_word_length = mean([len(word) for word in words])
    exclamation_ratio = cleaned.count("!") / max(len(sentences), 1)
    comma_ratio = cleaned.count(",") / max(len(sentences), 1)
    lowercase_i_ratio = cleaned.count(" i ") / max(len(words), 1)
    generic_phrase_hits = sum(cleaned.lower().count(phrase) for phrase in GENERIC_PHRASES)
    generic_phrase_ratio = generic_phrase_hits / max(len(sentences), 1)
    abstract_word_ratio = sum(1 for word in words if word in ABSTRACT_WORDS) / len(words)
    personal_marker_ratio = sum(1 for word in words if word in PERSONAL_MARKERS) / len(words)
    sentence_openers = [" ".join(split_words(sentence)[:2]) for sentence in sentences if split_words(sentence)]
    repeated_openers = 1 - (len(set(sentence_openers)) / max(len(sentence_openers), 1))
    short_informal_human = min(
        1.0,
        clamp((60 - len(words)) / 30.0)
        * clamp(personal_marker_ratio / 0.12)
        * clamp((4.8 - avg_word_length) / 1.3)
        * clamp((0.08 - generic_phrase_ratio) / 0.08)
        * clamp((0.06 - abstract_word_ratio) / 0.06)
        * clamp((0.16 - repeated_bigrams) / 0.16),
    )

    score = (
        clamp((0.56 - sentence_variation) / 0.56) * 0.2
        + clamp((0.52 - paragraph_variation) / 0.52) * 0.08
        + clamp((0.54 - lexical_diversity) / 0.2) * 0.1
        + clamp(repeated_bigrams / 0.2) * 0.1
        + clamp(repeated_words / 0.42) * 0.08
        + clamp((transition_ratio - 0.01) / 0.03) * 0.08
        + clamp((0.12 - exclamation_ratio) / 0.12) * 0.03
        + clamp((comma_ratio - 0.6) / 1.8) * 0.04
        + clamp((avg_word_length - 4.6) / 1.8) * 0.02
        + clamp((0.04 - punctuation_density) / 0.04) * 0.02
        + clamp(generic_phrase_ratio / 0.45) * 0.18
        + clamp(abstract_word_ratio / 0.09) * 0.08
        + clamp((0.02 - personal_marker_ratio) / 0.02) * 0.1
        + clamp(repeated_openers / 0.18) * 0.05
        - short_informal_human * 0.22
        - clamp(lowercase_i_ratio / 0.03) * 0.03
    )
    score = clamp(score)

    signals = {
        "lexical_diversity": round(lexical_diversity, 3),
        "sentence_burstiness": round(sentence_variation, 3),
        "paragraph_burstiness": round(paragraph_variation, 3),
        "repeated_bigram_ratio": round(repeated_bigrams, 3),
        "repeated_word_ratio": round(repeated_words, 3),
        "transition_ratio": round(transition_ratio, 3),
        "generic_phrase_ratio": round(generic_phrase_ratio, 3),
        "abstract_word_ratio": round(abstract_word_ratio, 3),
        "personal_marker_ratio": round(personal_marker_ratio, 3),
        "repeated_sentence_openers": round(repeated_openers, 3),
        "short_informal_human": round(short_informal_human, 3),
        "punctuation_density": round(punctuation_density, 3),
        "average_word_length": round(avg_word_length, 2),
    }

    explanation = build_explanation(
        lexical_diversity=lexical_diversity,
        sentence_variation=sentence_variation,
        repeated_bigrams=repeated_bigrams,
        transition_ratio=transition_ratio,
        generic_phrase_ratio=generic_phrase_ratio,
        personal_marker_ratio=personal_marker_ratio,
        short_informal_human=short_informal_human,
        ai_score=score,
    )
    return score, signals, explanation


def ml_score(text: str) -> float | None:
    model = get_ml_model()
    if model is None:
        return None
    probability = model.predict_proba([text])[0][1]
    return float(probability)


def analyze_text(text: str) -> dict:
    cleaned = text.strip()
    words = split_words(cleaned)
    sentences = split_sentences(cleaned)

    if len(words) < 30:
        return {
            "error": "Please enter at least 30 words for a more reliable result.",
            "word_count": len(words),
        }

    heuristic_probability, signals, explanation = heuristic_score(cleaned)
    ml_probability = ml_score(cleaned)
    final_probability = (
        0.42 * heuristic_probability + 0.58 * ml_probability
        if ml_probability is not None
        else heuristic_probability
    )
    final_probability -= signals["short_informal_human"] * 0.14
    final_probability = clamp(final_probability)

    if final_probability >= 0.62:
        verdict = "Likely AI-written"
    elif final_probability >= 0.4:
        verdict = "Mixed or uncertain"
    else:
        verdict = "Likely human-written"

    model_status = "loaded" if ml_probability is not None else "missing"
    if ml_probability is None:
        explanation.append("The ML model is not trained yet, so the result is currently heuristic-only.")
    else:
        explanation.append("The final result blends the heuristic engine with a lightweight TF-IDF logistic model.")

    return {
        "verdict": verdict,
        "ai_probability": round(final_probability * 100, 2),
        "confidence": round(abs(final_probability - 0.5) * 200, 2),
        "word_count": len(words),
        "sentence_count": len(sentences),
        "heuristic_probability": round(heuristic_probability * 100, 2),
        "ml_probability": round(ml_probability * 100, 2) if ml_probability is not None else None,
        "model_status": model_status,
        "signals": signals,
        "explanation": explanation,
    }


def build_explanation(
    *,
    lexical_diversity: float,
    sentence_variation: float,
    repeated_bigrams: float,
    transition_ratio: float,
    generic_phrase_ratio: float,
    personal_marker_ratio: float,
    short_informal_human: float,
    ai_score: float,
) -> list[str]:
    notes: list[str] = []

    if sentence_variation < 0.35:
        notes.append("Sentence lengths are very even, which often appears in generated text.")
    else:
        notes.append("Sentence lengths vary enough to look more naturally written.")

    if lexical_diversity < 0.46:
        notes.append("The wording repeats more than expected, reducing vocabulary variety.")
    else:
        notes.append("Vocabulary variety is fairly healthy.")

    if repeated_bigrams > 0.08:
        notes.append("Repeated word-pair patterns suggest templated phrasing.")

    if transition_ratio > 0.018:
        notes.append("There are many connector words like 'however' or 'moreover', a common AI habit.")

    if generic_phrase_ratio > 0.2:
        notes.append("The writing leans on polished but generic stock phrases, which is common in AI text.")

    if personal_marker_ratio < 0.01:
        notes.append("The passage has very few concrete or personal anchors, making it read more generically.")
    elif short_informal_human > 0.45:
        notes.append("The short, first-person, informal style is a strong human-writing signal here.")

    if ai_score < 0.43:
        notes.append("Overall, the text has enough irregularity to lean human.")
    elif ai_score < 0.68:
        notes.append("The signals are mixed, so this should be treated as a weak indication.")
    else:
        notes.append("Several smoothness and repetition signals push the result toward AI-written.")

    return notes
