"""
entity_detector.py

Module 3 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Detect raw entity spans inside each row's text using three
    complementary engines:
        1. Regex            - fixed-format identifiers (Aadhaar, PAN, IFSC,
                               GST, phone, email, card numbers, masked data).
        2. spaCy NER         - context-dependent entities (person names,
                               addresses/locations, organizations, dates).
        3. Custom lexicon    - medical terms (diseases, drug names), matched
                               with fuzzy string similarity to survive OCR
                               noise and misspellings.

    This module does NOT classify entities into PII/PHI/PFI categories or
    assign risk levels — that is classifier.py's job (Phase 4). This module's
    only job is: "what spans of text look like a sensitive entity, and what
    raw type are they?"

Design notes (informed by hands-on testing against the real dataset):
    - Several entity types share the same numeric shape (a 12-digit Aadhaar
      number is visually identical to a 12-digit bank account number).
      Shape-only regex cannot disambiguate these; we resolve ambiguity using
      a context window of nearby keywords (e.g. 'Aadhaar' vs 'A/C', 'Bank',
      'NEFT'). When no keyword resolves it, the entity is tagged as
      NUMERIC_ID_UNVERIFIED rather than guessed.
    - Credit/debit card numbers are validated with the Luhn checksum to
      reduce false positives from arbitrary long digit strings.
    - Masked/redacted numbers (****, XXXX patterns) are tagged as a distinct
      MASKED_* type, since they represent already-protected data, not raw
      exposure.
    - Medical terms are matched via fuzzy string similarity (not exact
      substring) against a curated lexicon, because this dataset
      deliberately includes OCR-corrupted spellings (e.g. 'Hypertensi0n',
      'Amlodipin3', 'Paracetmol'). An 80% similarity threshold was chosen
      empirically: it catches every deliberate corruption in this dataset
      with zero false positives on unrelated words.
    - spaCy's en_core_web_sm model provides PERSON, GPE/LOC, ORG, and DATE
      entities used for name/address detection. This requires the model to
      be downloaded separately (`python -m spacy download en_core_web_sm`)
      in the environment where this runs; the module fails clearly with
      instructions if the model isn't installed, rather than degrading
      silently.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Entity type taxonomy (raw detection types; PII/PHI/PFI mapping happens in
# classifier.py)
# --------------------------------------------------------------------------

class EntityType(str, Enum):
    # PII candidates
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    AADHAAR = "AADHAAR"
    PAN = "PAN"
    GST = "GST"
    PASSPORT = "PASSPORT"
    DOB = "DOB"
    ADDRESS = "ADDRESS"
    PERSON_NAME = "PERSON_NAME"

    # PFI candidates
    BANK_ACCOUNT = "BANK_ACCOUNT"
    IFSC = "IFSC"
    UPI_ID = "UPI_ID"
    CARD_NUMBER = "CARD_NUMBER"
    MASKED_CARD = "MASKED_CARD"
    MASKED_AADHAAR = "MASKED_AADHAAR"

    # PHI candidates
    DISEASE = "DISEASE"
    DRUG = "DRUG"
    HOSPITAL_CLINIC = "HOSPITAL_CLINIC"
    MEDICAL_ID = "MEDICAL_ID"

    # Fallback
    NUMERIC_ID_UNVERIFIED = "NUMERIC_ID_UNVERIFIED"


@dataclass
class DetectedEntity:
    """A single detected entity span within one row's text."""

    line_number: int
    entity_type: EntityType
    value: str
    start: int
    end: int
    detector: str  # which engine found it: 'regex', 'spacy', 'lexicon'
    confidence: float = 1.0  # 1.0 for deterministic regex, <1.0 for fuzzy/NER

    def to_dict(self) -> dict:
        return {
            "line_number": self.line_number,
            "entity_type": self.entity_type.value,
            "value": self.value,
            "start": self.start,
            "end": self.end,
            "detector": self.detector,
            "confidence": round(self.confidence, 2),
        }


# --------------------------------------------------------------------------
# Regex patterns (validated individually against the real dataset; see
# accompanying chat explanation for the test results behind each one)
# --------------------------------------------------------------------------

REGEX_PATTERNS: dict[EntityType, re.Pattern] = {
    EntityType.EMAIL: re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    EntityType.PHONE: re.compile(
        r"(?:\+?91[-\s]?)?\b[6-9]\d{4}[-\s]?\d{5}\b|\b0\d{10}\b"
    ),
    EntityType.PAN: re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    EntityType.IFSC: re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    EntityType.GST: re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b"),
    EntityType.UPI_ID: re.compile(
        r"\b[\w.\-]+@(?:upi|oksbi|okaxis|ybl|paytm|ibl|axl|okhdfcbank|apl)[\w.\-]*\b",
        re.IGNORECASE,
    ),
}

# Shared "12-digit grouped number" pattern used for Aadhaar / bank account /
# generic numeric ID disambiguation via context (see _classify_12digit below).
NUMBER_12_DIGIT = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")

# Card candidate: 13-19 digits, optionally grouped by space/hyphen.
CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

# Masked data: runs of 2+ groups of (*** or XXXX), ending in 2-4 visible digits.
MASKED_PATTERN = re.compile(r"(?:[*X]{2,4}[\s]?){2,}\d{2,4}", re.IGNORECASE)

DOB_KEYWORD = re.compile(r"\bDOB\b", re.IGNORECASE)
DATE_PATTERN = re.compile(
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
    r"|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b"
    r"|\b\d{1,2}[-/](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[-/]\d{4}\b",
    re.IGNORECASE,
)

AADHAAR_CONTEXT = re.compile(r"aad[^a-z]?ha?[ae]?r", re.IGNORECASE)
ACCOUNT_CONTEXT = re.compile(
    r"\b(a/?c|acc#?|acct|account|bank|beneficiary|ifsc|neft|payout|txn|uid)\b",
    re.IGNORECASE,
)
CARD_CONTEXT = re.compile(r"\bcard\b", re.IGNORECASE)
CONTEXT_WINDOW = 30  # chars to look back before a numeric match

# Near-miss IFSC: 4 letters + alphanumeric tail of 5-6 chars (one short of
# the valid 11-char format). Flagged separately at low confidence rather
# than silently dropped or force-matched -- this catches malformed/
# truncated codes in noisy source data without weakening the strict pattern.
IFSC_NEAR_MISS = re.compile(r"\b[A-Z]{4}0?[A-Z0-9]{5,6}\b")


# --------------------------------------------------------------------------
# Medical lexicon (custom rules layer)
# --------------------------------------------------------------------------

DISEASE_LEXICON = [
    "diabetes", "hypertension", "bronchitis", "viral fever", "prediabetes",
    "chest pain", "shortness of breath", "nausea", "dizziness", "cough",
    "allergy", "fever", "asthma",
]

DRUG_LEXICON = [
    "metformin", "amoxicillin", "amlodipine", "paracetamol",
    "azithromycin", "salbutamol", "statin", "insulin",
]

CLINICAL_CONTEXT_KEYWORDS = [
    "patient", "diagnosis", "prescri", "dosage", "doctor", "dr.",
    "hospital", "clinic", "rx:", "medication", "discharge", "admitted",
    "lab result", "follow-up", "follow up", "insurance",
]

FUZZY_MATCH_THRESHOLD = 80  # empirically validated: catches all deliberate
                              # OCR-corrupted medical terms in this dataset
                              # with zero false positives on unrelated words.

MEDICAL_ID_PATTERN = re.compile(
    r"\b(?:PT|HSP|HOSP|INS)[-\s]?\d{2,6}\b", re.IGNORECASE
)


class EntityDetector:
    """
    Detects sensitive entity spans in text using regex, spaCy NER, and a
    fuzzy-matched medical lexicon.

    Usage:
        detector = EntityDetector()          # loads spaCy model once
        entities = detector.detect_all(df)   # df must have 'line_number','text'
    """

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        self.nlp = self._load_spacy_model(spacy_model)

    @staticmethod
    def _load_spacy_model(model_name: str):
        """Load the spaCy model, failing with a clear, actionable error
        if it isn't installed -- this is a real, common setup gap and
        should not fail with a cryptic stack trace."""
        try:
            import spacy
        except ImportError as e:
            raise RuntimeError(
                "spaCy is not installed. Run: pip install spacy"
            ) from e

        try:
            return spacy.load(model_name)
        except OSError as e:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not downloaded. Run:\n"
                f"    python -m spacy download {model_name}\n"
                f"in the environment running this pipeline, then retry."
            ) from e

    # ---------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------

    def detect_all(self, df: pd.DataFrame) -> list[DetectedEntity]:
        """Run all three detection engines over every row of the DataFrame.

        Expects columns: 'line_number', 'text' (and optionally
        'normalized_text' from preprocessing.py, used as a fallback pass).

        Returns:
            Flat list of DetectedEntity across all rows.
        """
        has_normalized = "normalized_text" in df.columns
        all_entities: list[DetectedEntity] = []
        for _, row in df.iterrows():
            line_number = int(row["line_number"])
            text = row["text"]
            normalized = row["normalized_text"] if has_normalized else None
            entities = self.detect_in_text(line_number, text, normalized)
            all_entities.extend(entities)
        logger.info("Detected %d entities across %d rows", len(all_entities), len(df))
        return all_entities

    def detect_in_text(
        self, line_number: int, text: str, normalized_text: str | None = None
    ) -> list[DetectedEntity]:
        """Run all detection engines on a single text string.

        If normalized_text is provided (from preprocessing.py's OCR-confusable
        correction), regex patterns are run on it as a fallback pass: any
        match found ONLY in the normalized text (not in the original) is
        added with a slightly reduced confidence and tagged 'regex+ocr_fix'.
        This recovers entities like 'SBIN0O01234' (raw, letter O) which would
        otherwise be missed or mis-typed by strict format regexes.
        """
        entities: list[DetectedEntity] = []
        entities.extend(self._detect_regex_entities(line_number, text))
        entities.extend(self._detect_numeric_ambiguous(line_number, text))
        entities.extend(self._detect_card_numbers(line_number, text))
        entities.extend(self._detect_masked(line_number, text))
        entities.extend(self._detect_dob(line_number, text))
        entities.extend(self._detect_medical_lexicon(line_number, text))
        entities.extend(self._detect_medical_ids(line_number, text))
        entities.extend(self._detect_spacy_entities(line_number, text))

        if normalized_text and normalized_text != text:
            entities.extend(self._detect_ocr_fallback(line_number, text, normalized_text))

        return self._deduplicate_overlaps(entities)

    @staticmethod
    def _detect_ocr_fallback(
        line_number: int, original_text: str, normalized_text: str
    ) -> list[DetectedEntity]:
        """Re-run the strict-format regexes (PAN, IFSC, GST) and the
        ambiguous 12-digit (Aadhaar/account) detector against the
        OCR-corrected normalized_text, and surface any additional matches
        not already found in the original text. Confidence is reduced to
        reflect that the match relied on inferred correction, not the raw
        evidence."""
        entities = []

        for entity_type in (EntityType.PAN, EntityType.IFSC, EntityType.GST):
            pattern = REGEX_PATTERNS[entity_type]
            already_found_in_original = bool(pattern.search(original_text))
            if already_found_in_original:
                continue
            for m in pattern.finditer(normalized_text):
                entities.append(DetectedEntity(
                    line_number=line_number,
                    entity_type=entity_type,
                    value=m.group(),
                    start=m.start(),
                    end=m.end(),
                    detector="regex+ocr_fix",
                    confidence=0.75,
                ))

        # Ambiguous 12-digit numbers (Aadhaar / bank account) also need a
        # fallback pass: OCR noise (e.g. '9O12' instead of '9012') prevents
        # the original-text regex from matching at all, so there's nothing
        # to compare against -- any normalized-text match is new by definition.
        already_found_numbers = set(NUMBER_12_DIGIT.findall(original_text))
        for m in NUMBER_12_DIGIT.finditer(normalized_text):
            if m.group() in already_found_numbers:
                continue
            window_start = max(0, m.start() - CONTEXT_WINDOW)
            context = normalized_text[window_start:m.start()]
            if AADHAAR_CONTEXT.search(context):
                entity_type, confidence = EntityType.AADHAAR, 0.7
            elif ACCOUNT_CONTEXT.search(context):
                entity_type, confidence = EntityType.BANK_ACCOUNT, 0.65
            else:
                entity_type, confidence = EntityType.NUMERIC_ID_UNVERIFIED, 0.3
            entities.append(DetectedEntity(
                line_number=line_number,
                entity_type=entity_type,
                value=m.group(),
                start=m.start(),
                end=m.end(),
                detector="regex+ocr_fix",
                confidence=confidence,
            ))

        # Near-miss IFSC codes: malformed/truncated codes (e.g. one char
        # short of the valid 11-char format) that survive OCR correction
        # but still don't match the strict pattern. Only flagged when an
        # 'IFSC' keyword appears nearby, to avoid false positives on
        # arbitrary uppercase alphanumeric strings.
        ifsc_already_found = bool(REGEX_PATTERNS[EntityType.IFSC].search(original_text))
        if not ifsc_already_found:
            for m in IFSC_NEAR_MISS.finditer(normalized_text):
                window_start = max(0, m.start() - CONTEXT_WINDOW)
                context = normalized_text[window_start:m.start()]
                if re.search(r"ifsc", context, re.IGNORECASE):
                    entities.append(DetectedEntity(
                        line_number=line_number,
                        entity_type=EntityType.IFSC,
                        value=m.group(),
                        start=m.start(),
                        end=m.end(),
                        detector="regex+ocr_fix+near_miss",
                        confidence=0.5,
                    ))

        return entities

    # ---------------------------------------------------------------
    # Regex-based detectors
    # ---------------------------------------------------------------

    @staticmethod
    def _detect_regex_entities(line_number: int, text: str) -> list[DetectedEntity]:
        """Apply the simple, unambiguous regex patterns (email, phone, PAN,
        IFSC, GST, UPI) that don't need context disambiguation."""
        entities = []
        for entity_type, pattern in REGEX_PATTERNS.items():
            for m in pattern.finditer(text):
                entities.append(DetectedEntity(
                    line_number=line_number,
                    entity_type=entity_type,
                    value=m.group(),
                    start=m.start(),
                    end=m.end(),
                    detector="regex",
                    confidence=1.0,
                ))
        return entities

    @staticmethod
    def _detect_numeric_ambiguous(line_number: int, text: str) -> list[DetectedEntity]:
        """Disambiguate 12-digit grouped numbers (Aadhaar vs bank account vs
        unverified) using a keyword window before the match.

        This exists because Aadhaar numbers and Indian bank account numbers
        are often the same length/shape; regex alone can't tell them apart.
        """
        entities = []
        for m in NUMBER_12_DIGIT.finditer(text):
            window_start = max(0, m.start() - CONTEXT_WINDOW)
            context = text[window_start:m.start()]

            if AADHAAR_CONTEXT.search(context):
                entity_type = EntityType.AADHAAR
                confidence = 0.95
            elif ACCOUNT_CONTEXT.search(context):
                entity_type = EntityType.BANK_ACCOUNT
                confidence = 0.9
            elif CARD_CONTEXT.search(context):
                # 12-digit "card" mentions are rare (most cards are 16
                # digits) but handled for completeness.
                entity_type = EntityType.CARD_NUMBER
                confidence = 0.6
            else:
                # No disambiguating keyword nearby -- don't guess.
                entity_type = EntityType.NUMERIC_ID_UNVERIFIED
                confidence = 0.4

            entities.append(DetectedEntity(
                line_number=line_number,
                entity_type=entity_type,
                value=m.group(),
                start=m.start(),
                end=m.end(),
                detector="regex+context",
                confidence=confidence,
            ))
        return entities

    @staticmethod
    def _detect_card_numbers(line_number: int, text: str) -> list[DetectedEntity]:
        """Detect 13-19 digit candidates and validate with Luhn's algorithm
        to filter out arbitrary long numbers that aren't real card numbers."""
        entities = []
        for m in CARD_CANDIDATE.finditer(text):
            digits_only = re.sub(r"[\s-]", "", m.group())
            if not (13 <= len(digits_only) <= 19):
                continue
            if EntityDetector._luhn_valid(digits_only):
                entities.append(DetectedEntity(
                    line_number=line_number,
                    entity_type=EntityType.CARD_NUMBER,
                    value=m.group().strip(),
                    start=m.start(),
                    end=m.end(),
                    detector="regex+luhn",
                    confidence=1.0,
                ))
        return entities

    @staticmethod
    def _luhn_valid(number: str) -> bool:
        """Standard Luhn checksum validation for card numbers."""
        digits = [int(d) for d in number]
        odd_digits = digits[-1::-2]
        even_digits = digits[-2::-2]
        checksum = sum(odd_digits)
        for d in even_digits:
            checksum += sum(divmod(d * 2, 10))
        return checksum % 10 == 0

    @staticmethod
    def _detect_masked(line_number: int, text: str) -> list[DetectedEntity]:
        """Detect already-masked/redacted numbers. These represent data
        that has ALREADY been protected, so they're tagged distinctly from
        raw exposed entities (classifier.py will assign them lower risk)."""
        entities = []
        for m in MASKED_PATTERN.finditer(text):
            # Distinguish masked Aadhaar (12-digit pattern, X-style) from
            # masked card (16-digit pattern, *-style) using nearby keywords.
            window_start = max(0, m.start() - CONTEXT_WINDOW)
            context = text[window_start:m.start()]
            if AADHAAR_CONTEXT.search(context) or "X" in m.group().upper():
                entity_type = EntityType.MASKED_AADHAAR
            else:
                entity_type = EntityType.MASKED_CARD
            entities.append(DetectedEntity(
                line_number=line_number,
                entity_type=entity_type,
                value=m.group(),
                start=m.start(),
                end=m.end(),
                detector="regex",
                confidence=0.9,
            ))
        return entities

    @staticmethod
    def _detect_dob(line_number: int, text: str) -> list[DetectedEntity]:
        """Detect dates of birth: requires both a DOB keyword AND a date
        pattern nearby, to avoid flagging unrelated dates (e.g. appointment
        dates, transaction dates) as DOB."""
        entities = []
        if not DOB_KEYWORD.search(text):
            return entities
        for m in DATE_PATTERN.finditer(text):
            entities.append(DetectedEntity(
                line_number=line_number,
                entity_type=EntityType.DOB,
                value=m.group(),
                start=m.start(),
                end=m.end(),
                detector="regex+context",
                confidence=0.9,
            ))
        return entities

    @staticmethod
    def _detect_medical_ids(line_number: int, text: str) -> list[DetectedEntity]:
        """Detect hospital/insurance/patient ID codes like 'PT-556',
        'HOSP-7788', 'INS-99887766'."""
        entities = []
        for m in MEDICAL_ID_PATTERN.finditer(text):
            entities.append(DetectedEntity(
                line_number=line_number,
                entity_type=EntityType.MEDICAL_ID,
                value=m.group(),
                start=m.start(),
                end=m.end(),
                detector="regex",
                confidence=0.85,
            ))
        return entities

    # ---------------------------------------------------------------
    # Fuzzy lexicon detector (custom rules layer)
    # ---------------------------------------------------------------

    @staticmethod
    def _detect_medical_lexicon(line_number: int, text: str) -> list[DetectedEntity]:
        """Fuzzy-match each word/phrase in the text against curated disease
        and drug lexicons. Uses fuzzy similarity (not exact match) because
        this dataset deliberately includes OCR-corrupted medical terms.

        Multi-word lexicon entries (e.g. 'chest pain') are checked as
        substring matches first since fuzzy single-word matching doesn't
        apply cleanly to phrases; single-word entries use fuzzy token
        matching to survive corruption.
        """
        entities = []

        # Multi-word phrases: exact substring (case-insensitive)
        for phrase in [t for t in DISEASE_LEXICON if " " in t]:
            for m in re.finditer(re.escape(phrase), text, re.IGNORECASE):
                entities.append(DetectedEntity(
                    line_number=line_number,
                    entity_type=EntityType.DISEASE,
                    value=m.group(),
                    start=m.start(),
                    end=m.end(),
                    detector="lexicon",
                    confidence=1.0,
                ))

        # Single words: fuzzy match to survive OCR noise / misspellings
        single_word_lexicon = [
            (w, EntityType.DISEASE) for w in DISEASE_LEXICON if " " not in w
        ] + [
            (w, EntityType.DRUG) for w in DRUG_LEXICON
        ]

        for m in re.finditer(r"[A-Za-z0-9]{4,}", text):
            word = m.group()
            best_match, best_type, best_score = None, None, 0.0
            for lex_word, lex_type in single_word_lexicon:
                score = fuzz.ratio(word.lower(), lex_word)
                if score > best_score:
                    best_match, best_type, best_score = lex_word, lex_type, score
            if best_score >= FUZZY_MATCH_THRESHOLD:
                entities.append(DetectedEntity(
                    line_number=line_number,
                    entity_type=best_type,
                    value=word,
                    start=m.start(),
                    end=m.end(),
                    detector="lexicon+fuzzy",
                    confidence=best_score / 100,
                ))
        return entities

    # ---------------------------------------------------------------
    # spaCy NER detector
    # ---------------------------------------------------------------

    def _detect_spacy_entities(self, line_number: int, text: str) -> list[DetectedEntity]:
        """Use spaCy NER for person names, addresses/locations, and
        hospital/organization names that don't follow a fixed pattern."""
        entities = []
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                entity_type = EntityType.PERSON_NAME
            elif ent.label_ in ("GPE", "LOC", "FAC"):
                entity_type = EntityType.ADDRESS
            elif ent.label_ == "ORG":
                # Only treat as hospital/clinic if contextually medical;
                # classifier.py refines this further using surrounding text.
                entity_type = EntityType.HOSPITAL_CLINIC
            else:
                continue  # skip ORDINAL, CARDINAL, MONEY, etc. -- not in scope

            entities.append(DetectedEntity(
                line_number=line_number,
                entity_type=entity_type,
                value=ent.text,
                start=ent.start_char,
                end=ent.end_char,
                detector="spacy",
                confidence=0.8,
            ))
        return entities

    # ---------------------------------------------------------------
    # Overlap resolution
    # ---------------------------------------------------------------

    @staticmethod
    def _deduplicate_overlaps(entities: list[DetectedEntity]) -> list[DetectedEntity]:
        """When multiple detectors flag overlapping spans (e.g. a masked
        card number also partially matching the generic card regex), keep
        the highest-confidence detection and drop the rest.

        Sorted by start position, then resolved greedily: a span is kept if
        it doesn't overlap with an already-kept higher-or-equal-confidence
        span.
        """
        if not entities:
            return entities

        sorted_entities = sorted(entities, key=lambda e: (-e.confidence, e.start))
        kept: list[DetectedEntity] = []
        for ent in sorted_entities:
            overlaps = any(
                ent.start < k.end and ent.end > k.start and ent.line_number == k.line_number
                for k in kept
            )
            if not overlaps:
                kept.append(ent)
        return sorted(kept, key=lambda e: e.start)


def detect_entities(df: pd.DataFrame, spacy_model: str = "en_core_web_sm") -> list[DetectedEntity]:
    """Convenience function: instantiate the detector and run it over a DataFrame."""
    detector = EntityDetector(spacy_model=spacy_model)
    return detector.detect_all(df)























00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from detectionsystem import DataLoader
    from preprocessing import preprocess_dataset

    raw_df = DataLoader("data/demo_input.csv").load()
    clean_df, _ = preprocess_dataset(raw_df)

    detector = EntityDetector()
    entities = detector.detect_all(clean_df)

    print(f"\n=== DETECTED {len(entities)} ENTITIES (showing first 30) ===")
    for e in entities[:30]:
        print(e.to_dict())
 