"""
preprocessing.py

Module 2 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Clean the loaded dataset (duplicates, nulls, whitespace) WITHOUT
    destroying the raw text that entity_detector.py needs to operate on.

Design notes:
    - This dataset intentionally contains OCR-style corruption
      (e.g. '9O87654321' with a letter O instead of zero, 'Aad'haar')
      as an adversarial test case. Aggressive normalization (lowercasing,
      stripping punctuation) would erase signal that PII/PFI regexes
      depend on (case-sensitive PAN format, '+', '-', '.' in
      phones/emails).
    - So we keep two text representations:
        'text'             -> untouched, original. Used for extraction
                               and for displaying evidence in reports.
        'normalized_text'  -> a *light*, reversible OCR-confusable
                               correction pass, used only as a fallback
                               matching layer in entity_detector.py when
                               a direct regex match on 'text' fails.
    - Row-level deduplication and null-handling operate on the dataset
      as a whole (safe, non-destructive to content).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

import pandas as pd

import detectionsystem
from detectionsystem import DataLoader

logger = logging.getLogger(__name__)


# Common OCR confusable substitutions, applied only in the normalized
# column. Order matters: longer/more specific patterns are not needed
# here since these are single-character swaps, but we keep the mapping
# explicit and inspectable rather than a black-box library call.
OCR_CONFUSABLES: dict[str, str] = {
    "O": "0",   # letter O used in place of zero (digit contexts handled by caller)
    "o": "0",
    "I": "1",   # letter I used in place of one
    "l": "1",   # lowercase L used in place of one
}


@dataclass
class PreprocessingReport:
    """Summary of what preprocessing changed, for transparency in logs/reports."""

    rows_before: int
    rows_after_dedup: int
    duplicates_removed: int
    rows_with_empty_text: int
    rows_after_null_handling: int

    def __str__(self) -> str:
        return (
            f"Rows before: {self.rows_before}\n"
            f"Duplicates removed: {self.duplicates_removed}\n"
            f"Rows with empty text removed: {self.rows_with_empty_text}\n"
            f"Rows after preprocessing: {self.rows_after_null_handling}"
        )


class Preprocessor:
    """Cleans a loaded DataFrame in preparation for entity detection."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df_original = df.copy()
        self.df: pd.DataFrame | None = None
        self.report: PreprocessingReport | None = None

    def run(self) -> pd.DataFrame:
        """Execute the full preprocessing sequence and return the cleaned DataFrame."""
        rows_before = len(self.df_original)

        df = self._remove_duplicates(self.df_original)
        rows_after_dedup = len(df)

        df, n_empty = self._handle_nulls(df)
        df = self._clean_whitespace(df)
        df = self._add_normalized_column(df)

        self.df = df
        self.report = PreprocessingReport(
            rows_before=rows_before,
            rows_after_dedup=rows_after_dedup,
            duplicates_removed=rows_before - rows_after_dedup,
            rows_with_empty_text=n_empty,
            rows_after_null_handling=len(df),
        )
        logger.info("Preprocessing complete: %s", self.report)
        return df

    @staticmethod
    def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """Drop exact duplicate text rows (keep first occurrence).

        We deliberately do NOT deduplicate on line_number alone, since the
        text content is the actual unit of value here.
        """
        before = len(df)
        df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
        removed = before - len(df)
        if removed:
            logger.info("Removed %d duplicate row(s)", removed)
        return df

    @staticmethod
    def _handle_nulls(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Drop rows where text is null/empty/whitespace-only after load.

        These rows carry no extractable content, so keeping them only
        adds noise to every downstream module (entity counts, reports).
        """
        df = df.copy()
        is_empty = df["text"].isna() | (df["text"].str.strip() == "")
        n_empty = int(is_empty.sum())
        if n_empty:
            logger.warning("Dropping %d row(s) with empty text", n_empty)
        return df[~is_empty].reset_index(drop=True), n_empty

    @staticmethod
    def _clean_whitespace(df: pd.DataFrame) -> pd.DataFrame:
        """Collapse internal multi-space/tab/newline runs to a single space
        and strip leading/trailing whitespace.

        This is safe (does not change entity content) and improves regex
        matching consistency in Phase 3, since some rows contain irregular
        spacing (e.g. 'Aadhaar  :   1234 5678 9012').
        """
        df = df.copy()
        df["text"] = (
            df["text"]
            .apply(lambda t: unicodedata.normalize("NFKC", t))  # normalize unicode forms
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        return df

    @staticmethod
    def _add_normalized_column(df: pd.DataFrame) -> pd.DataFrame:
        """Add 'normalized_text': a fallback-matching variant with common
        OCR confusables corrected, ONLY in digit-adjacent contexts, so we
        don't wrongly rewrite real letters (e.g. don't turn 'Ravi' into
        'Ravi' -> no change, but '9O876' -> '90876').

        We apply substitutions only when the character is surrounded by
        digits, which targets exactly the adversarial rows in this dataset
        (phone/Aadhaar/account numbers with a stray O/I/l) without mangling
        ordinary words.
        """
        df = df.copy()
        df["normalized_text"] = df["text"].apply(Preprocessor._normalize_ocr_confusables)
        return df

    @staticmethod
    def _normalize_ocr_confusables(text: str) -> str:
        """Replace O/o/I/l with 0/0/1/1 only when adjacent to digits on
        at least one side, to safely target OCR noise in numeric strings
        (e.g. '9O87654321' -> '908765 4321'... actually '908765 4321' is
        wrong; see inline example in docstring above) without corrupting
        normal words like 'On' or 'Island'.
        """
        def replace_if_digit_adjacent(match: re.Match) -> str:
            char = match.group(0)
            return OCR_CONFUSABLES.get(char, char)

        # Pattern: a confusable letter that has a digit immediately before
        # OR immediately after it.
        pattern = re.compile(r"(?<=\d)[OoIl]|[OoIl](?=\d)")
        return pattern.sub(replace_if_digit_adjacent, text)


def preprocess_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Convenience function: run preprocessing and return (df, report)."""
    proc = Preprocessor(df)
    cleaned = proc.run()
    return cleaned, proc.report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    raw_df = detectionsystem.DataLoader("data/demo_input.csv").load()
    cleaned_df, report = preprocess_dataset(raw_df)

    print("\n=== PREPROCESSING REPORT ===")
    print(report)

    print("\n=== SAMPLE: ORIGINAL vs NORMALIZED (OCR-noise rows) ===")
    # Show rows where normalization actually changed something —
    # these are exactly the adversarial OCR rows in this dataset.
    changed = cleaned_df[cleaned_df["text"] != cleaned_df["normalized_text"]]
    for _, row in changed.head(8).iterrows():
        print(f"\nLine {row['line_number']}")
        print(f"  original  : {row['text']}")
        print(f"  normalized: {row['normalized_text']}")
