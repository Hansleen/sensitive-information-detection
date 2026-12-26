"""
data_loader.py

Module 1 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Load the raw CSV dataset, validate that it has the expected schema,
    handle common file/encoding problems gracefully, and provide a quick
    summary of what was loaded so downstream modules can trust the data.

Design notes:
    - This dataset stores each "document" as one row of free text (column
      `Text`) with a `Line Number` identifier. Valida   tion here checks for
      *that* shape rather than assuming named PII columns, since the actual
      sensitive entities live inside the text and will be extracted later
      by entity_detector.py, not by this module.
    - Kept dependency-free (just pandas + stdlib) since loading shouldn't
      need NLP libraries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when the dataset cannot be loaded or fails schema validation."""


@dataclass
class DatasetSummary:
    """Lightweight container describing what was loaded, for logging/reporting."""

    n_rows: int
    n_columns: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    sample_rows: list[dict] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"Rows: {self.n_rows}",
            f"Columns ({self.n_columns}): {', '.join(self.columns)}",
            f"Dtypes: {self.dtypes}",
            f"Missing values: {self.missing_values}",
        ]
        return "\n".join(lines)


class DataLoader:
    """
    Loads and validates the sensitive-information source dataset.

    Expected schema:
        - A 'Line Number' column (int-like) used as a stable record ID.
        - A 'Text' column (string) containing the free-form text to scan
          for PII / PHI / PFI in later modules.

    The class is intentionally tolerant of column name casing/whitespace
    (e.g. "line_number", " Text ") since real-world exports vary, but it
    will raise DataLoadError if the required *concepts* are missing.
    """

    REQUIRED_COLUMNS = {"line_number", "text"}

    def __init__(self, filepath: str | Path, encoding_fallbacks: tuple[str, ...] = (
        "utf-8",
        "utf-8-sig",
        "latin-1",
        "cp1252",
    )) -> None:
        self.filepath = Path(filepath)
        self.encoding_fallbacks = encoding_fallbacks
        self.df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        """
        Load the CSV from disk into a validated, normalized DataFrame.

        Returns:
            pd.DataFrame with normalized column names: 'line_number', 'text'.

        Raises:
            DataLoadError: if the file is missing, unreadable in all
                attempted encodings, empty, or missing required columns.
        """
        self._check_file_exists()
        df = self._read_with_encoding_fallback()
        df = self._normalize_columns(df)
        self._validate_schema(df)
        df = self._validate_content(df)
        self.df = df
        logger.info("Loaded dataset: %d rows, %d columns from %s",
                     df.shape[0], df.shape[1], self.filepath)
        return df

    def _check_file_exists(self) -> None:
        if not self.filepath.exists():
            raise DataLoadError(f"File not found: {self.filepath}")
        if self.filepath.stat().st_size == 0:
            raise DataLoadError(f"File is empty: {self.filepath}")

    def _read_with_encoding_fallback(self) -> pd.DataFrame:
        """Try a sequence of encodings; many real-world CSVs (especially
        OCR-derived or Excel-exported ones) aren't clean UTF-8."""
        last_error: Exception | None = None
        for enc in self.encoding_fallbacks:
            try:
                df = pd.read_csv(self.filepath, encoding=enc)
                logger.debug("Read succeeded with encoding=%s", enc)
                return df
            except UnicodeDecodeError as e:
                last_error = e
                logger.warning("Encoding %s failed, trying next fallback", enc)
            except pd.errors.EmptyDataError as e:
                raise DataLoadError(f"File has no parseable data: {self.filepath}") from e
            except pd.errors.ParserError as e:
                raise DataLoadError(f"CSV parsing failed: {e}") from e
        raise DataLoadError(
            f"Could not decode {self.filepath} with any of {self.encoding_fallbacks}"
        ) from last_error

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to lowercase/underscored for consistent
        access across all downstream modules."""
        df = df.copy()
        df.columns = [
            str(c).strip().lower().replace(" ", "_") for c in df.columns
        ]
        return df

    def _validate_schema(self, df: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise DataLoadError(
                f"Dataset is missing required column(s): {missing}. "
                f"Found columns: {list(df.columns)}"
            )

    @staticmethod
    def _validate_content(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce types and warn (not fail) on missing text, since a blank
        row is a data-quality issue for reporting, not a fatal error."""
        df = df.copy()
        df["line_number"] = pd.to_numeric(df["line_number"], errors="coerce").astype("Int64")
        df["text"] = df["text"].astype(str)

        n_missing_text = df["text"].isin(["", "nan", "None"]).sum()
        if n_missing_text:
            logger.warning("%d row(s) have empty/missing text", n_missing_text)

        n_missing_id = df["line_number"].isna().sum()
        if n_missing_id:
            logger.warning("%d row(s) have invalid/missing line_number", n_missing_id)

        return df

    def summarize(self, n_samples: int = 5) -> DatasetSummary:
        """Produce a DatasetSummary for logging or the Phase 0 report.

        Raises:
            DataLoadError: if called before load().
        """
        if self.df is None:
            raise DataLoadError("Call load() before summarize().")

        df = self.df
        return DatasetSummary(
            n_rows=df.shape[0],
            n_columns=df.shape[1],
            columns=list(df.columns),
            dtypes={c: str(t) for c, t in df.dtypes.items()},
            missing_values={c: int(df[c].isna().sum()) for c in df.columns},
            sample_rows=df.head(n_samples).to_dict(orient="records"),
        )


def load_dataset(filepath: str | Path) -> pd.DataFrame:
    """Convenience function: load + return the validated DataFrame in one call."""
    loader = DataLoader(filepath)
    return loader.load()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    loader = DataLoader("data/demo_input.csv")
    data = loader.load()
    summary = loader.summarize()

    print("\n=== DATASET SUMMARY ===")
    print(summary)
    print("\n=== SAMPLE ROWS ===")
    for row in summary.sample_rows:
        print(row)



        