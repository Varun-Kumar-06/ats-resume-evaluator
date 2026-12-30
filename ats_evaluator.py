"""ATS Resume Evaluator.

Compare a resume against a job description and report two things:
1. A match score from 0 to 100. It shows how close the meanings of the two
   texts are. It is not a test of the candidate's ability.
2. An explainable score breakdown: overall score, semantic similarity,
   keyword coverage, and section completeness.
3. A list of job description keywords that are missing from the resume.
   Keywords are ranked by importance. Weak, generic words are ignored.
   A keyword in SKILLS or EXPERIENCE counts fully. A keyword in SUMMARY or
   EDUCATION counts only in part, so it can still be reported as missing.
4. Which standard resume sections exist and which are missing.
5. Optional rewrite suggestions. With --suggest, an LLM gives concrete edits
   such as "Add a bullet under EXPERIENCE that shows Docker usage." The API
   key comes from .env. With --no-llm, or with no key, offline tips are used
   and no API call is made.

Related terms count as the same skill. For example, "ML" counts as
"machine learning", and "k8s" counts as "kubernetes". Both texts are
normalized with these groups before scoring, so the score also sees the match.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import pdfplumber
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"

DEFAULT_JOB_DESCRIPTION = (
    "We are looking for a machine learning engineer with experience in Python, "
    "PyTorch, and NLP. Familiarity with transformers and cloud deployment is a plus."
)

# The model reads about 256 word pieces at a time. Longer texts are split into
# chunks so that information near the end of a resume still counts.
CHUNK_SIZE_WORDS = 150

# Groups of terms that mean the same thing. The first term in each group is the
# standard form. The other terms are replaced with it before matching.
TERM_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("machine learning", ("ml",)),
    ("artificial intelligence", ("ai",)),
    ("natural language processing", ("nlp",)),
    ("deep learning", ("dl",)),
    ("computer vision", ("cv",)),
    ("large language model", ("llm", "llms", "large language models")),
    ("kubernetes", ("k8s",)),
    ("amazon web services", ("aws",)),
    ("google cloud platform", ("gcp",)),
    ("javascript", ("js",)),
    ("typescript", ("ts",)),
    ("user experience", ("ux",)),
    ("user interface", ("ui",)),
    ("object oriented programming", ("oop",)),
    ("machine learning operations", ("mlops",)),
    ("application programming interface", ("api", "apis")),
]

# Common job-posting words that do not name a real skill. They are removed from
# the missing-keyword list, together with the standard English stop words.
WEAK_WORDS = frozenset({
    "ability", "able", "applicant", "applicants", "candidate", "candidates",
    "company", "e.g", "engineer", "engineers", "excellent", "experience",
    "experienced", "familiar", "familiarity", "good", "great", "hiring",
    "i.e", "ideal", "join", "knowledge", "looking", "need", "needed",
    "needs", "opportunity", "plus", "prefer", "preferred", "proficient",
    "proficiency", "qualification", "qualifications", "require", "required",
    "requirement", "requirements", "responsibility", "responsibilities",
    "role", "seek", "seeking", "skill", "skills", "strong", "team", "teams",
    "using", "want", "wants", "work", "working",
})

STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | WEAK_WORDS)

# Standard resume section names and their common aliases. A header is a line
# with one of these names, with an optional colon.
SECTION_HEADERS: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "objective"),
    "skills": ("skills", "technical skills", "core skills", "key skills", "technologies"),
    "experience": (
        "experience", "work experience", "professional experience",
        "employment", "employment history",
    ),
    "education": ("education", "academic background"),
}

# How much a keyword in each section shows real evidence of the skill.
SECTION_WEIGHTS: dict[str, float] = {
    "summary": 0.4,
    "skills": 1.0,
    "experience": 1.0,
    "education": 0.6,
}

# Text before the first section header (name, title, contact details).
PREAMBLE_WEIGHT = 0.5


def _build_section_pattern() -> re.Pattern[str]:
    aliases = sorted(
        (alias for names in SECTION_HEADERS.values() for alias in names),
        key=len,
        reverse=True,
    )
    alternatives = "|".join(re.escape(alias) for alias in aliases)
    return re.compile(
        rf"^[ \t]*(?P<header>{alternatives})[ \t]*:?[ \t\r]*$",
        re.IGNORECASE | re.MULTILINE,
    )


_SECTION_HEADER_RE = _build_section_pattern()
_ALIAS_TO_SECTION = {
    alias: section
    for section, names in SECTION_HEADERS.items()
    for alias in names
}

# One keyword token: a word or short term such as C++, Node.js or
# scikit-learn. Multi-word phrases are built from adjacent tokens.
KEYWORD_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9+#\-]*(?:\.[a-zA-Z0-9+#\-]+)*\b"
_WORD_RE = re.compile(KEYWORD_PATTERN)

# A two-word skill is more useful than a single word, so it gets a small boost.
# This helps "cloud deployment" rank above single words like "deployment".
PHRASE_BOOST = 1.3

# Weights for the overall score. They sum to 1.0. Keyword coverage and section
# completeness are fractions from 0 to 1, so they are scaled to 0-100 first.
SEMANTIC_SCORE_WEIGHT = 0.5
KEYWORD_SCORE_WEIGHT = 0.3
SECTION_SCORE_WEIGHT = 0.2

SUPPORTED_RESUME_TYPES = {".pdf", ".txt"}


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it for all calls."""
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=None)
def _term_pattern(term: str) -> re.Pattern[str]:
    """Return a pattern that matches a whole term and not part of a longer word."""
    return re.compile(r"(?<![a-z0-9+#])" + re.escape(term) + r"(?![a-z0-9+#])")


def _build_replacements() -> list[tuple[re.Pattern[str], str]]:
    replacements = []
    for standard, aliases in TERM_GROUPS:
        for alias in aliases:
            replacements.append((_term_pattern(alias), standard))
    return replacements


_REPLACEMENTS = _build_replacements()


def normalize_text(text: str) -> str:
    """Return lowercase text with abbreviations replaced by their standard form.

    Example: "Built ML models with NLP" becomes
    "built machine learning models with natural language processing".
    """
    normalized = (text or "").lower()
    for pattern, standard in _REPLACEMENTS:
        normalized = pattern.sub(standard, normalized)
    return normalized


def contains_term(normalized_text: str, term: str) -> bool:
    """Return True if `term` appears in the already-normalized text as a whole term."""
    return _term_pattern(term).search(normalized_text) is not None


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Return all text from a PDF file. Raise FileNotFoundError if it is missing."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    with pdfplumber.open(path) as pdf:
        pages = (page.extract_text() or "" for page in pdf.pages)
        return "\n".join(pages).strip()


def parse_sections(text: str) -> dict[str, str]:
    """Return the content of each resume section found by its header.

    Example: "SUMMARY" and "Skills:" are section headers. The content runs to
    the next header. If a section name appears twice, the content is joined.
    """
    text = text or ""
    matches = list(_SECTION_HEADER_RE.finditer(text))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        section = _ALIAS_TO_SECTION[match.group("header").lower()]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = text[match.end():end].strip()
        previous = sections.get(section, "")
        sections[section] = f"{previous}\n{content}".strip()
    return sections


def report_sections(text: str) -> tuple[list[str], list[str]]:
    """Return (sections present, sections missing) in standard order."""
    found = parse_sections(text)
    present = [name for name in SECTION_HEADERS if name in found]
    missing = [name for name in SECTION_HEADERS if name not in found]
    return present, missing


def _weighted_section_texts(normalized_resume: str) -> list[tuple[str, float]]:
    """Split a normalized resume into (text, weight) pairs for keyword matching.

    A resume with no known section header is one part with full weight, so
    plain text resumes are not penalized.
    """
    matches = list(_SECTION_HEADER_RE.finditer(normalized_resume))
    if not matches:
        return [(normalized_resume, 1.0)]
    parts: list[tuple[str, float]] = []
    preamble = normalized_resume[:matches[0].start()].strip()
    if preamble:
        parts.append((preamble, PREAMBLE_WEIGHT))
    for index, match in enumerate(matches):
        section = _ALIAS_TO_SECTION[match.group("header").lower()]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized_resume)
        content = normalized_resume[match.end():end].strip()
        parts.append((content, SECTION_WEIGHTS[section]))
    return parts


def load_resume(resume_path: str | Path) -> str:
    """Load resume text from a .pdf or .txt file. Raise ValueError for other types."""
    path = Path(resume_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    if suffix == ".txt":
        if not path.is_file():
            raise FileNotFoundError(f"Text file not found: {path}")
        return path.read_text(encoding="utf-8", errors="ignore")
    supported = ", ".join(sorted(SUPPORTED_RESUME_TYPES))
    raise ValueError(
        f"Unsupported resume format: {suffix or '(none)'}. Supported types: {supported}"
    )


def _split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE_WORDS) -> list[str]:
    """Split text into chunks of at most `chunk_size` words."""
    words = text.split()
    return [
        " ".join(words[start:start + chunk_size])
        for start in range(0, len(words), chunk_size)
    ]


def _embed_text(text: str) -> np.ndarray:
    """Return one averaged, normalized embedding vector for a whole document."""
    chunks = _split_into_chunks(text)
    vectors = get_model().encode(chunks, normalize_embeddings=True)
    return vectors.mean(axis=0, keepdims=True)


def validate_text(text: str, label: str) -> str:
    """Return stripped text, or raise ValueError with a clear message if it is empty."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError(f"{label} is empty.")
    return cleaned


def compute_similarity(resume_text: str, jd_text: str) -> float:
    """Return how similar the resume and job description are, from 0 to 100."""
    resume_text = validate_text(resume_text, "Resume text")
    jd_text = validate_text(jd_text, "Job description")
    resume_vector = _embed_text(normalize_text(resume_text))
    jd_vector = _embed_text(normalize_text(jd_text))
    score = float(cosine_similarity(resume_vector, jd_vector)[0][0])
    # Clamp small rounding errors so the result stays in the 0-100 range.
    return max(0.0, min(1.0, score)) * 100


def _iter_adjacent_word_pairs(text: str) -> Iterator[tuple[re.Match[str], re.Match[str]]]:
    """Yield word matches that sit next to each other with only spaces between.

    Pairs that cross punctuation or line breaks are skipped, so pairs like
    "engineer, python" or "cloud\ndeployment" are not treated as phrases.
    """
    tokens = list(_WORD_RE.finditer(text))
    for first, second in zip(tokens, tokens[1:]):
        gap = text[first.end():second.start()]
        if gap and gap.strip() == "":
            yield first, second


def _standard_phrase_spans(normalized_text: str) -> list[tuple[int, int]]:
    """Return positions of multi-word standard terms in normalized text."""
    spans = []
    for standard, _ in TERM_GROUPS:
        if " " in standard:
            pattern = _term_pattern(standard)
            spans.extend(match.span() for match in pattern.finditer(normalized_text))
    return spans


def _presence(resume_parts: list[tuple[str, float]], term: str) -> float:
    """Return the section-weighted evidence that the resume shows `term`.

    The value is 1.0 (full) when the term is in SKILLS, EXPERIENCE, or an
    unsectioned resume. It is lower in SUMMARY or EDUCATION, and 0.0 when the
    term is absent.
    """
    return max(
        (weight for text, weight in resume_parts if contains_term(text, term)),
        default=0.0,
    )


def _top_jd_keywords(jd_normalized: str, top_n: int) -> list[str]:
    """Return up to `top_n` important keywords from the normalized job text.

    Keywords are one word ("docker") or two adjacent words ("cloud deployment"),
    best first. They are ranked by their TF-IDF weight in the job description,
    with a small boost for two-word phrases. Standard stop words and WEAK_WORDS
    are removed.
    """
    vectorizer = TfidfVectorizer(
        stop_words=STOP_WORDS,
        max_features=500,
        token_pattern=KEYWORD_PATTERN,
        lowercase=True,
    )
    try:
        tfidf = vectorizer.fit_transform([jd_normalized])
    except ValueError:
        # No usable words in the job description (for example, only stop words).
        return []

    weights = {
        name: float(weight)
        for name, weight in zip(
            vectorizer.get_feature_names_out(), tfidf.toarray()[0]
        )
        if weight > 0.0
    }
    candidates: list[tuple[float, str]] = [
        (weight, word) for word, weight in weights.items()
    ]

    # Two adjacent job description words that together make a phrase, such as
    # "cloud deployment".
    standard_spans = _standard_phrase_spans(jd_normalized)
    seen_phrases: set[str] = set()
    for first_match, second_match in _iter_adjacent_word_pairs(jd_normalized):
        first = first_match.group(0).lower()
        second = second_match.group(0).lower()
        if first not in weights or second not in weights:
            continue
        # Skip a piece of a longer standard term, such as "learning models"
        # from "machine learning models". A full standard term is kept.
        span = (first_match.start(), second_match.end())
        if any(
            start < span[1] and span[0] < end and (start, end) != span
            for start, end in standard_spans
        ):
            continue
        phrase = f"{first} {second}"
        if phrase in seen_phrases:
            continue
        seen_phrases.add(phrase)
        score = (weights[first] + weights[second]) * PHRASE_BOOST
        candidates.append((score, phrase))

    candidates.sort(key=lambda item: (-item[0], item[1]))

    # Do not keep a single word if a more complete phrase with that word is
    # already kept (for example, skip "deployment" after "cloud deployment").
    selected: list[str] = []
    for _, term in candidates:
        term_words = set(term.split())
        if any(
            term_words <= set(chosen.split()) or set(chosen.split()) <= term_words
            for chosen in selected
        ):
            continue
        selected.append(term)
        if len(selected) == top_n:
            break
    return selected


def find_missing_keywords(resume_text: str, jd_text: str, top_n: int = 10) -> list[str]:
    """Return the top job description keywords that the resume does not show fully.

    Keywords are one word or two adjacent words. Related terms count as present:
    if the resume has "ML", then "machine learning" is not reported as missing.
    A keyword counts fully in SKILLS, EXPERIENCE, or an unsectioned resume. It
    counts only in part in SUMMARY, EDUCATION, or the text above the first
    header, so it is still reported as missing in those places.
    """
    jd_text = validate_text(jd_text, "Job description")
    if top_n <= 0:
        return []

    resume_parts = _weighted_section_texts(normalize_text(resume_text))
    top_keywords = _top_jd_keywords(normalize_text(jd_text), top_n)
    return [term for term in top_keywords if _presence(resume_parts, term) < 1.0]


def evaluate_text(
    resume_text: str,
    jd_text: str = DEFAULT_JOB_DESCRIPTION,
    top_n: int = 10,
) -> dict[str, float | list[str]]:
    """Return the score breakdown for resume text against job description text.

    The breakdown has these keys:
    - overall: weighted score from 0 to 100.
    - semantic_similarity: meaning similarity from 0 to 100.
    - keyword_coverage: average section-weighted presence of the top `top_n`
      job description keywords, from 0 to 1. 1.0 means all are in SKILLS or
      EXPERIENCE.
    - section_completeness: fraction of the four standard sections found,
      from 0 to 1.
    - missing_keywords: top keywords that the resume does not show fully.
    """
    semantic = compute_similarity(resume_text, jd_text)
    jd_text = validate_text(jd_text, "Job description")

    resume_parts = _weighted_section_texts(normalize_text(resume_text))
    top_keywords = _top_jd_keywords(normalize_text(jd_text), top_n)
    missing_keywords = [
        term for term in top_keywords if _presence(resume_parts, term) < 1.0
    ]
    coverage = (
        sum(_presence(resume_parts, term) for term in top_keywords)
        / len(top_keywords)
        if top_keywords
        else 0.0
    )

    present_sections, _ = report_sections(resume_text)
    completeness = len(present_sections) / len(SECTION_HEADERS)

    overall = (
        SEMANTIC_SCORE_WEIGHT * semantic
        + KEYWORD_SCORE_WEIGHT * coverage * 100
        + SECTION_SCORE_WEIGHT * completeness * 100
    )
    return {
        "overall": round(overall, 1),
        "semantic_similarity": round(semantic, 1),
        "keyword_coverage": round(coverage, 2),
        "section_completeness": round(completeness, 2),
        "missing_keywords": missing_keywords,
    }


def evaluate_resume(
    resume_path: str | Path,
    jd_text: str = DEFAULT_JOB_DESCRIPTION,
    top_n: int = 10,
) -> dict[str, float | list[str]]:
    """Return the score breakdown for one resume file."""
    return evaluate_text(load_resume(resume_path), jd_text, top_n=top_n)


# The API key is read from the .env file next to this script. It is never
# written in the code. Copy .env.example to .env and fill in your values.
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# BytePlus ModelArk uses an OpenAI-compatible chat completions API.
ARK_API_URL = "https://ark.cn-oschina-1.volces.com/api/v3/chat/completions"
LLM_TIMEOUT_SECONDS = 30
MAX_SUGGESTIONS = 8
MAX_RESUME_CHARS_IN_PROMPT = 6000
MAX_JD_CHARS_IN_PROMPT = 2000


class LLMSuggestionError(RuntimeError):
    """Raised when the LLM cannot return usable rewrite suggestions."""


def _load_llm_config() -> tuple[str, str, str] | None:
    """Return (api_key, model, url) from the environment, or None if not set."""
    api_key = os.getenv("ARK_API_KEY", "").strip()
    model = os.getenv("ARK_MODEL", "").strip()
    url = os.getenv("ARK_BASE_URL", "").strip() or ARK_API_URL
    if not api_key or not model:
        return None
    return api_key, model, url


def fallback_suggestions(
    missing_keywords: list[str],
    missing_sections: list[str],
) -> list[str]:
    """Return offline rewrite tips from the score breakdown. No LLM is used."""
    suggestions = [
        f"Add a bullet under EXPERIENCE that shows {keyword} usage."
        for keyword in missing_keywords
    ]
    suggestions.extend(
        f'Add a "{section.upper()}" section with a clear header.'
        for section in missing_sections
    )
    if not suggestions:
        suggestions.append(
            "Add numbers to each EXPERIENCE bullet to show the size and result of your work."
        )
    return suggestions[:MAX_SUGGESTIONS]


def _build_llm_messages(
    resume_text: str,
    jd_text: str,
    missing_keywords: list[str],
    missing_sections: list[str],
) -> list[dict[str, str]]:
    system = (
        "You are a resume writing assistant. Give short, concrete edits that "
        "the candidate can make to the resume. Each edit must name the resume "
        "section and the action. Example: 'Add a bullet under EXPERIENCE that "
        "shows Docker usage.' Do not invent jobs, dates, or skills. Return only "
        "a JSON array of plain strings, with no other text."
    )
    user = (
        "Missing keywords: " + (", ".join(missing_keywords) or "none") + "\n"
        "Missing sections: " + (", ".join(missing_sections) or "none") + "\n\n"
        "Resume:\n" + resume_text[:MAX_RESUME_CHARS_IN_PROMPT] + "\n\n"
        "Job description:\n" + jd_text[:MAX_JD_CHARS_IN_PROMPT]
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _parse_llm_suggestions(content: str) -> list[str]:
    """Return a list of suggestion strings from an LLM reply."""
    text = (content or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        pass
    if isinstance(data, dict):
        data = data.get("suggestions")
    if isinstance(data, list):
        items = [str(item).strip() for item in data if str(item).strip()]
        if items:
            return items[:MAX_SUGGESTIONS]
    items = [
        re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        for line in text.splitlines()
    ]
    items = [line for line in items if line]
    if not items:
        raise LLMSuggestionError("The LLM returned no suggestions.")
    return items[:MAX_SUGGESTIONS]


def llm_suggestions(
    resume_text: str,
    jd_text: str,
    missing_keywords: list[str],
    missing_sections: list[str],
    timeout: float = LLM_TIMEOUT_SECONDS,
) -> list[str]:
    """Ask the LLM for rewrite suggestions. Raise LLMSuggestionError on failure."""
    config = _load_llm_config()
    if config is None:
        raise LLMSuggestionError("ARK_API_KEY or ARK_MODEL is not set in .env.")
    api_key, model, url = config
    payload = {
        "model": model,
        "messages": _build_llm_messages(
            resume_text, jd_text, missing_keywords, missing_sections
        ),
        "temperature": 0.3,
        "max_tokens": 400,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(
            url, headers=headers, json=payload, timeout=timeout
        )
    except requests.RequestException as error:
        raise LLMSuggestionError(f"LLM request failed: {error}") from error
    if response.status_code >= 400:
        raise LLMSuggestionError(
            f"LLM request failed with HTTP {response.status_code}."
        )
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LLMSuggestionError("The LLM reply has an unexpected format.") from error
    return _parse_llm_suggestions(content)


def suggest_rewrites(
    resume_text: str,
    jd_text: str,
    missing_keywords: list[str],
    missing_sections: list[str],
    use_llm: bool = True,
    timeout: float = LLM_TIMEOUT_SECONDS,
) -> tuple[list[str], str]:
    """Return (suggestions, source).

    With use_llm=True and a valid .env setup, the suggestions come from the
    LLM. If the LLM is off, not set up, or fails, the source starts with
    "offline" and the list holds offline tips. No exception is raised.
    """
    reason = "offline"
    if use_llm:
        try:
            return (
                llm_suggestions(
                    resume_text, jd_text, missing_keywords, missing_sections,
                    timeout=timeout,
                ),
                "llm",
            )
        except LLMSuggestionError as error:
            reason = f"offline: {error}"
    return fallback_suggestions(missing_keywords, missing_sections), reason


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score a resume against a job description and explain the score."
    )
    parser.add_argument("resume", help="Path to the resume file (.pdf or .txt)")
    parser.add_argument(
        "-j", "--jd-file",
        help="Path to a text file with the job description. Default: built-in example.",
    )
    parser.add_argument(
        "-n", "--top-n", type=int, default=10,
        help="How many missing keywords to show (default: 10)",
    )
    parser.add_argument(
        "-s", "--suggest", action="store_true",
        help=(
            "Print rewrite suggestions. Uses the LLM when ARK_API_KEY and "
            "ARK_MODEL are set in .env; otherwise uses offline tips."
        ),
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Do not call the LLM. Use only the offline path, with no API cost.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.jd_file:
            jd_text = Path(args.jd_file).read_text(encoding="utf-8", errors="ignore")
        else:
            jd_text = DEFAULT_JOB_DESCRIPTION
        resume_text = load_resume(args.resume)
        result = evaluate_text(resume_text, jd_text, top_n=args.top_n)
        present_sections, missing_sections = report_sections(resume_text)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Match Score: {result['overall']:.1f}/100")
    print(f"  Semantic similarity: {result['semantic_similarity']:.1f}/100")
    print(f"  Keyword coverage: {result['keyword_coverage']:.2f}")
    print(f"  Section completeness: {result['section_completeness']:.2f}")
    print("Sections found: " + (", ".join(present_sections) or "none"))
    print("Missing sections: " + (", ".join(missing_sections) or "none"))
    missing_keywords = result["missing_keywords"]
    if missing_keywords:
        print("Missing keywords: " + ", ".join(missing_keywords))
    else:
        print("Missing keywords: none")

    if args.suggest:
        suggestions, source = suggest_rewrites(
            resume_text,
            jd_text,
            missing_keywords,
            missing_sections,
            use_llm=not args.no_llm,
        )
        label = "LLM" if source == "llm" else source
        print(f"Suggestions ({label}):")
        for index, suggestion in enumerate(suggestions, start=1):
            print(f"  {index}. {suggestion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
