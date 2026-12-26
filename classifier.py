"""
classifier.py

Module 4 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Take the raw EntityType assigned by entity_detector.py and classify
    each detected entity into:
        1. Category:    PII, PHI, PFI, or UNKNOWN
        2. Sensitivity:  High, Medium, or Low risk

    This module does NOT re-detect anything -- it only maps and scores
    what entity_detector.py already found.

Design notes:
    - Category mapping is a direct lookup for most entity types, but a few
      are handled with explicit rules rather than a static table:
        * MEDICAL_ID -> always PHI (hospital/insurance identifiers only
          appear in clinical contexts in this system's scope).
        * NUMERIC_ID_UNVERIFIED -> UNKNOWN category. We deliberately do NOT
          guess PII/PFI for an entity the detector itself couldn't confirm;
          forcing a category here would silently launder uncertainty into
          false confidence for anyone reading the final report.
    - Risk level is NOT a simple function of category. It depends on three
      independent factors, each of which can override the others:
        1. Base sensitivity of the entity type (a full Aadhaar number is
           inherently more dangerous if leaked than a phone number).
        2. Masking state -- MASKED_CARD / MASKED_AADHAAR are already
           redacted, so they are capped at Low risk regardless of type,
           since the actual exposure is minimal.
        3. Detection confidence -- a low-confidence guess (e.g. an
           OCR-recovered near-miss at 0.5 confidence, or an unresolved
           numeric ID at 0.3) is capped below what the entity type would
           normally warrant, since flagging an uncertain guess as
           "High Risk" would overstate the system's certainty.
      The cap-based approach (rather than a weighted score) keeps every
      classification traceable to a specific, statable reason -- important
      for a system whose whole purpose is producing trustworthy structured
      output about sensitive data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from entity_detector import DetectedEntity, EntityType

logger = logging.getLogger(__name__)


class Category(str, Enum):
    PII = "PII"
    PHI = "PHI"
    PFI = "PFI"
    UNKNOWN = "UNKNOWN"


class RiskLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


# --------------------------------------------------------------------------
# Category mapping: EntityType -> Category
# --------------------------------------------------------------------------

CATEGORY_MAP: dict[EntityType, Category] = {
    # PII
    EntityType.EMAIL: Category.PII,
    EntityType.PHONE: Category.PII,
    EntityType.AADHAAR: Category.PII,
    EntityType.PAN: Category.PII,
    EntityType.GST: Category.PII,
    EntityType.PASSPORT: Category.PII,
    EntityType.DOB: Category.PII,
    EntityType.ADDRESS: Category.PII,
    EntityType.PERSON_NAME: Category.PII,
    EntityType.MASKED_AADHAAR: Category.PII,

    # PFI
    EntityType.BANK_ACCOUNT: Category.PFI,
    EntityType.IFSC: Category.PFI,
    EntityType.UPI_ID: Category.PFI,
    EntityType.CARD_NUMBER: Category.PFI,
    EntityType.MASKED_CARD: Category.PFI,

    # PHI
    EntityType.DISEASE: Category.PHI,
    EntityType.DRUG: Category.PHI,
    EntityType.HOSPITAL_CLINIC: Category.PHI,
    EntityType.MEDICAL_ID: Category.PHI,

    # Unresolved -- intentionally not mapped to a confident category
    EntityType.NUMERIC_ID_UNVERIFIED: Category.UNKNOWN,
}


# --------------------------------------------------------------------------
# Base risk level by entity type (before masking/confidence adjustments)
# --------------------------------------------------------------------------

BASE_RISK_MAP: dict[EntityType, RiskLevel] = {
    # High: directly identifying, government-issued, or financially
    # exploitable on their own.
    EntityType.AADHAAR: RiskLevel.HIGH,
    EntityType.PAN: RiskLevel.HIGH,
    EntityType.GST: RiskLevel.HIGH,
    EntityType.PASSPORT: RiskLevel.HIGH,
    EntityType.CARD_NUMBER: RiskLevel.HIGH,
    EntityType.BANK_ACCOUNT: RiskLevel.HIGH,
    EntityType.IFSC: RiskLevel.HIGH,  # only dangerous paired with an account,
                                       # but we score per-entity, not per-row,
                                       # so we treat it conservatively here.
    EntityType.UPI_ID: RiskLevel.HIGH,
    EntityType.DISEASE: RiskLevel.HIGH,  # health condition disclosure
    EntityType.MEDICAL_ID: RiskLevel.HIGH,

    # Medium: identifying but less immediately exploitable alone, or
    # useful mainly in combination with other entities.
    EntityType.PHONE: RiskLevel.MEDIUM,
    EntityType.EMAIL: RiskLevel.MEDIUM,
    EntityType.DOB: RiskLevel.MEDIUM,
    EntityType.ADDRESS: RiskLevel.MEDIUM,
    EntityType.PERSON_NAME: RiskLevel.MEDIUM,
    EntityType.DRUG: RiskLevel.MEDIUM,
    EntityType.HOSPITAL_CLINIC: RiskLevel.MEDIUM,

    # Low: already-protected or non-identifying on their own.
    EntityType.MASKED_CARD: RiskLevel.LOW,
    EntityType.MASKED_AADHAAR: RiskLevel.LOW,
    EntityType.NUMERIC_ID_UNVERIFIED: RiskLevel.LOW,
}


# Confidence thresholds used to cap risk level regardless of entity type.
# A detection the system itself isn't confident about should never be
# reported as High Risk -- that would overstate certainty to whoever reads
# the final report and acts on it.
CONFIDENCE_HIGH_RISK_FLOOR = 0.8   # below this, High caps down to Medium
CONFIDENCE_MEDIUM_RISK_FLOOR = 0.5  # below this, Medium caps down to Low

# Entity types representing already-masked/redacted data. These are
# capped at Low risk regardless of base type, since the sensitive value
# itself is not exposed -- only its presence/shape is.
MASKED_TYPES = {EntityType.MASKED_CARD, EntityType.MASKED_AADHAAR}


@dataclass
class ClassifiedEntity:
    """A DetectedEntity enriched with category and risk level."""

    entity: DetectedEntity
    category: Category
    risk_level: RiskLevel
    risk_reason: str  # human-readable justification, for transparency

    def to_dict(self) -> dict:
        base = self.entity.to_dict()
        base.update({
            "category": self.category.value,
            "risk_level": self.risk_level.value,
            "risk_reason": self.risk_reason,
        })
        return base


class Classifier:
    """Maps DetectedEntity objects to (Category, RiskLevel) with a
    traceable reason for every decision."""

    def classify_all(self, entities: list[DetectedEntity]) -> list[ClassifiedEntity]:
        classified = [self.classify(e) for e in entities]
        logger.info("Classified %d entities", len(classified))
        return classified

    def classify(self, entity: DetectedEntity) -> ClassifiedEntity:
        category = self._classify_category(entity)
        risk_level, reason = self._classify_risk(entity)
        return ClassifiedEntity(
            entity=entity,
            category=category,
            risk_level=risk_level,
            risk_reason=reason,
        )

    @staticmethod
    def _classify_category(entity: DetectedEntity) -> Category:
        return CATEGORY_MAP.get(entity.entity_type, Category.UNKNOWN)

    @staticmethod
    def _classify_risk(entity: DetectedEntity) -> tuple[RiskLevel, str]:
        """Determine risk level via: base type -> masking override ->
        confidence cap. Each step can only lower risk, never raise it
        above the entity type's base level."""

        base_risk = BASE_RISK_MAP.get(entity.entity_type, RiskLevel.LOW)
        reasons = [f"base risk for {entity.entity_type.value} is {base_risk.value}"]

        # Masking override: already-redacted data is capped at Low,
        # regardless of what type it represents.
        if entity.entity_type in MASKED_TYPES:
            reasons.append("value is already masked/redacted -> capped at Low")
            return RiskLevel.LOW, "; ".join(reasons)

        # Confidence cap: low-confidence detections are capped down,
        # since reporting them at full risk would overstate certainty.
        risk = base_risk
        if base_risk == RiskLevel.HIGH and entity.confidence < CONFIDENCE_HIGH_RISK_FLOOR:
            risk = RiskLevel.MEDIUM
            reasons.append(
                f"confidence {entity.confidence:.2f} < {CONFIDENCE_HIGH_RISK_FLOOR} "
                f"-> capped from High to Medium"
            )
        elif base_risk == RiskLevel.MEDIUM and entity.confidence < CONFIDENCE_MEDIUM_RISK_FLOOR:
            risk = RiskLevel.LOW
            reasons.append(
                f"confidence {entity.confidence:.2f} < {CONFIDENCE_MEDIUM_RISK_FLOOR} "
                f"-> capped from Medium to Low"
            )

        return risk, "; ".join(reasons)


def classify_entities(entities: list[DetectedEntity]) -> list[ClassifiedEntity]:
    """Convenience function: instantiate the classifier and run it."""
    return Classifier().classify_all(entities)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from detectionsystem import DataLoader
    from preprocessing import preprocess_dataset
    from entity_detector import EntityDetector

    raw_df = DataLoader("data/demo_input.csv").load()
    clean_df, _ = preprocess_dataset(raw_df)

    # Note: requires `python -m spacy download en_core_web_sm` to run the
    # full detector including name/address detection. See entity_detector.py.
    detector = EntityDetector()
    entities = detector.detect_all(clean_df)

    classified = classify_entities(entities)

    print(f"\n=== CLASSIFIED {len(classified)} ENTITIES (showing first 20) ===")
    for c in classified[:20]:
        print(c.to_dict())
