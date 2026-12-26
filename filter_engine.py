"""
filter_engine.py

Module 5 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Convert classified entities into the final structured record format:
        Original_Text | Entity | Entity_Type | Category | Sensitivity_Level

    "Filtering" here means shaping and selecting fields for the final
    schema -- it does NOT mean silently discarding ambiguous or low-risk
    detections. Every entity the system found is represented in the output,
    because hiding an uncertain detection is worse than labeling it as
    uncertain.

Design notes:
    - Rows that produced zero entities still appear in the structured
      output as a single explicit "no entities detected" record. This
      matters for audit purposes: a reviewer needs to be able to tell
      "this row was scanned and found clean" apart from "this row was
      never processed."
    - UNKNOWN-category entities (e.g. an ambiguous numeric ID the detector
      couldn't confidently resolve) are kept, not dropped, and marked with
      `is_flagged_for_review=True` so a human reviewer can triage them
      separately from confirmed PII/PHI/PFI.
    - The class accepts an optional minimum-confidence threshold for
      EXCLUDING entities from the structured output, defaulting to 0.0
      (nothing excluded). This is exposed as a parameter rather than a
      hardcoded cutoff, since "how much noise tolerance is acceptable" is
      a policy decision for whoever runs the pipeline, not something this
      module should decide unilaterally.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from classifier import Category, ClassifiedEntity, RiskLevel

logger = logging.getLogger(__name__)


@dataclass
class StructuredRecord:
    """One row of the final output schema."""

    line_number: int
    original_text: str
    entity: str | None
    entity_type: str | None
    category: str
    sensitivity_level: str
    is_flagged_for_review: bool
    detector: str | None = None
    confidence: float | None = None

    def to_dict(self) -> dict:
        return {
            "Line_Number": self.line_number,
            "Original_Text": self.original_text,
            "Entity": self.entity,
            "Entity_Type": self.entity_type,
            "Category": self.category,
            "Sensitivity_Level": self.sensitivity_level,
            "Is_Flagged_For_Review": self.is_flagged_for_review,
            "Detector": self.detector,
            "Confidence": self.confidence,
        }


class FilterEngine:
    """
    Builds the final structured record set from classified entities.

    Usage:
        engine = FilterEngine(min_confidence=0.0)
        records = engine.build_records(df, classified_entities)
    """

    NO_ENTITY_PLACEHOLDER = "No sensitive entity detected"

    def __init__(self, min_confidence: float = 0.0) -> None:
        """
        Args:
            min_confidence: entities below this confidence are excluded
                from the structured output entirely (not just capped in
                risk, as classifier.py does -- fully excluded). Default 0.0
                keeps everything; raise this only if the consumer of this
                pipeline has explicitly decided to tolerate missed detections
                in exchange for fewer low-confidence rows in the report.
        """
        self.min_confidence = min_confidence

    def build_records(
        self,
        df: pd.DataFrame,
        classified_by_line: dict[int, list[ClassifiedEntity]],
    ) -> list[StructuredRecord]:
        """
        Build one StructuredRecord per detected entity, plus one
        "no entities detected" record for any row with none.

        Args:
            df: the preprocessed DataFrame (needs 'line_number', 'text').
            classified_by_line: mapping of line_number -> list of
                ClassifiedEntity for that line (see group_by_line() below).

        Returns:
            Flat list of StructuredRecord, one per entity (or one
            placeholder per empty row), in line-number order.
        """
        records: list[StructuredRecord] = []
        excluded_count = 0

        for _, row in df.iterrows():
            line_number = int(row["line_number"])
            text = row["text"]
            entities = classified_by_line.get(line_number, [])

            kept_entities = [
                c for c in entities if c.entity.confidence >= self.min_confidence
            ]
            excluded_count += len(entities) - len(kept_entities)

            if not kept_entities:
                records.append(self._build_empty_record(line_number, text))
                continue

            for classified in kept_entities:
                records.append(self._build_entity_record(line_number, text, classified))

        if excluded_count:
            logger.info(
                "Excluded %d entities below min_confidence=%.2f",
                excluded_count, self.min_confidence,
            )
        logger.info("Built %d structured records from %d rows", len(records), len(df))
        return records

    @staticmethod
    def _build_empty_record(line_number: int, text: str) -> StructuredRecord:
        """A row with no detected entities still gets one explicit record,
        so 'scanned and clean' is distinguishable from 'never processed'."""
        return StructuredRecord(
            line_number=line_number,
            original_text=text,
            entity=None,
            entity_type=None,
            category=Category.UNKNOWN.value,
            sensitivity_level=RiskLevel.LOW.value,
            is_flagged_for_review=False,
        )

    @staticmethod
    def _build_entity_record(
        line_number: int, text: str, classified: ClassifiedEntity
    ) -> StructuredRecord:
        is_unresolved = classified.category == Category.UNKNOWN
        return StructuredRecord(
            line_number=line_number,
            original_text=text,
            entity=classified.entity.value,
            entity_type=classified.entity.entity_type.value,
            category=classified.category.value,
            sensitivity_level=classified.risk_level.value,
            is_flagged_for_review=is_unresolved,
            detector=classified.entity.detector,
            confidence=round(classified.entity.confidence, 2),
        )

    @staticmethod
    def group_by_line(
        classified_entities: list[ClassifiedEntity],
    ) -> dict[int, list[ClassifiedEntity]]:
        """Group a flat list of ClassifiedEntity by their source line_number,
        for convenient lookup in build_records()."""
        grouped: dict[int, list[ClassifiedEntity]] = {}
        for c in classified_entities:
            grouped.setdefault(c.entity.line_number, []).append(c)
        return grouped

    @staticmethod
    def to_dataframe(records: list[StructuredRecord]) -> pd.DataFrame:
        """Convert structured records into a DataFrame matching the exact
        output schema requested: Original_Text | Entity | Entity_Type |
        Category | Sensitivity_Level (plus traceability columns)."""
        return pd.DataFrame([r.to_dict() for r in records])


def filter_and_structure(
    df: pd.DataFrame,
    classified_entities: list[ClassifiedEntity],
    min_confidence: float = 0.0,
) -> pd.DataFrame:
    """Convenience function: group, build records, and return as a DataFrame."""
    engine = FilterEngine(min_confidence=min_confidence)
    grouped = engine.group_by_line(classified_entities)
    records = engine.build_records(df, grouped)
    return engine.to_dataframe(records)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from detectionsystem import DataLoader
    from preprocessing import preprocess_dataset
    from entity_detector import EntityDetector
    from classifier import classify_entities

    raw_df = DataLoader("data/demo_input.csv").load()
    clean_df, _ = preprocess_dataset(raw_df)

    # Note: requires `python -m spacy download en_core_web_sm`.
    detector = EntityDetector()
    entities = detector.detect_all(clean_df)
    classified = classify_entities(entities)

    structured_df = filter_and_structure(clean_df, classified)

    print(f"\n=== STRUCTURED OUTPUT: {len(structured_df)} records ===")
    print(structured_df.head(20).to_string(index=False))
