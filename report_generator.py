"""
report_generator.py

Module 6 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Summarize the structured output from filter_engine.py into:
        - Entity counts (overall and by type)
        - Category counts (PII / PHI / PFI / UNKNOWN)
        - Sensitivity distribution (High / Medium / Low)
        - A summary table
        - Bar chart (entity type counts) and pie chart (category share)

    This module is purely a consumer of the structured DataFrame -- it does
    not detect, classify, or filter anything. Its only job is to make the
    pipeline's findings legible to a human reader.

Design notes:
    - "No entity detected" placeholder rows (from filter_engine.py) are
      excluded from entity-level counts and charts, since they don't
      represent a detected entity -- but the report still states how many
      such rows existed, since "X% of rows were clean" is itself a useful
      summary statistic.
    - Charts are saved as PNG files rather than displayed inline, since
      this module is meant to run headlessly as part of main.py's pipeline.
    - All counts are derived directly from the DataFrame with pandas
      groupby/value_counts -- no manual accumulation -- so the report can
      never drift out of sync with the actual structured data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend -- no display server needed
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SummaryReport:
    """All summary statistics derived from the structured output."""

    total_rows_scanned: int
    total_entities_detected: int
    rows_with_no_entities: int
    entity_type_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    sensitivity_counts: dict[str, int] = field(default_factory=dict)
    category_sensitivity_crosstab: dict[tuple[str, str], int] = field(default_factory=dict)
    flagged_for_review_count: int = 0

    def __str__(self) -> str:
        lines = [
            f"Rows scanned: {self.total_rows_scanned}",
            f"Entities detected: {self.total_entities_detected}",
            f"Rows with no entities: {self.rows_with_no_entities} "
            f"({self._pct(self.rows_with_no_entities, self.total_rows_scanned):.1f}%)",
            f"Flagged for review: {self.flagged_for_review_count}",
            "",
            "By category:",
        ]
        for cat, n in sorted(self.category_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {cat}: {n}")
        lines.append("")
        lines.append("By sensitivity level:")
        for level, n in sorted(self.sensitivity_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {level}: {n}")
        lines.append("")
        lines.append("By entity type:")
        for etype, n in sorted(self.entity_type_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {etype}: {n}")
        return "\n".join(lines)

    @staticmethod
    def _pct(n: int, total: int) -> float:
        return (n / total * 100) if total else 0.0


class ReportGenerator:
    """Builds summary statistics and charts from the structured DataFrame
    produced by filter_engine.py."""

    def __init__(self, output_dir: str | Path = "outputs") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_summary(self, structured_df: pd.DataFrame) -> SummaryReport:
        """Compute all summary statistics from the structured output.

        Expects columns: Line_Number, Entity, Entity_Type, Category,
        Sensitivity_Level, Is_Flagged_For_Review (as produced by
        filter_engine.to_dataframe()).
        """
        total_rows = structured_df["Line_Number"].nunique()
        is_empty_row = structured_df["Entity"].isna()
        entity_rows = structured_df[~is_empty_row]

        report = SummaryReport(
            total_rows_scanned=total_rows,
            total_entities_detected=len(entity_rows),
            rows_with_no_entities=int(is_empty_row.sum()),
            entity_type_counts=entity_rows["Entity_Type"].value_counts().to_dict(),
            category_counts=entity_rows["Category"].value_counts().to_dict(),
            sensitivity_counts=entity_rows["Sensitivity_Level"].value_counts().to_dict(),
            category_sensitivity_crosstab=(
                entity_rows.groupby(["Category", "Sensitivity_Level"]).size().to_dict()
            ),
            flagged_for_review_count=int(structured_df["Is_Flagged_For_Review"].sum()),
        )
        logger.info("Generated summary report: %d entities across %d rows",
                     report.total_entities_detected, report.total_rows_scanned)
        return report

    def build_summary_table(self, structured_df: pd.DataFrame) -> pd.DataFrame:
        """Build a Category x Sensitivity_Level pivot table -- the single
        table most useful for a quick compliance-style readout."""
        entity_rows = structured_df[structured_df["Entity"].notna()]
        table = pd.crosstab(
            entity_rows["Category"],
            entity_rows["Sensitivity_Level"],
            margins=True,
            margins_name="Total",
        )
        # Ensure consistent column order if present
        for col in ["High", "Medium", "Low", "Total"]:
            if col not in table.columns:
                table[col] = 0
        ordered_cols = [c for c in ["High", "Medium", "Low", "Total"] if c in table.columns]
        return table[ordered_cols]

    def plot_entity_type_bar_chart(
        self, structured_df: pd.DataFrame, filename: str = "entity_type_counts.png"
    ) -> Path:
        """Bar chart of entity counts by type, sorted descending."""
        entity_rows = structured_df[structured_df["Entity"].notna()]
        counts = entity_rows["Entity_Type"].value_counts().sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(8, max(4, len(counts) * 0.35)))
        ax.barh(counts.index, counts.values, color="#4472C4")
        ax.set_xlabel("Count")
        ax.set_title("Detected entities by type")
        for i, v in enumerate(counts.values):
            ax.text(v + 0.2, i, str(v), va="center", fontsize=8)
        fig.tight_layout()

        path = self.output_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Saved bar chart to %s", path)
        return path

    def plot_category_pie_chart(
        self, structured_df: pd.DataFrame, filename: str = "category_distribution.png"
    ) -> Path:
        """Pie chart of entity share by category (PII/PHI/PFI/UNKNOWN)."""
        entity_rows = structured_df[structured_df["Entity"].notna()]
        counts = entity_rows["Category"].value_counts()

        color_map = {
            "PII": "#4472C4", "PHI": "#ED7D31", "PFI": "#70AD47", "UNKNOWN": "#A5A5A5"
        }
        colors = [color_map.get(c, "#A5A5A5") for c in counts.index]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(
            counts.values,
            labels=counts.index,
            autopct=lambda pct: f"{pct:.1f}%\n({int(round(pct/100*counts.sum()))})",
            colors=colors,
            startangle=90,
        )
        ax.set_title("Entity distribution by category")
        fig.tight_layout()

        path = self.output_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Saved pie chart to %s", path)
        return path

    def plot_sensitivity_bar_chart(
        self, structured_df: pd.DataFrame, filename: str = "sensitivity_distribution.png"
    ) -> Path:
        """Bar chart of entity counts by sensitivity level, in High/Medium/Low order."""
        entity_rows = structured_df[structured_df["Entity"].notna()]
        order = ["High", "Medium", "Low"]
        counts = entity_rows["Sensitivity_Level"].value_counts().reindex(order, fill_value=0)
        color_map = {"High": "#C00000", "Medium": "#FFC000", "Low": "#70AD47"}

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(counts.index, counts.values, color=[color_map[l] for l in counts.index])
        ax.set_ylabel("Count")
        ax.set_title("Entities by sensitivity level")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.5, str(v), ha="center", fontsize=9)
        fig.tight_layout()

        path = self.output_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Saved sensitivity chart to %s", path)
        return path

    def generate_all(self, structured_df: pd.DataFrame) -> dict:
        """Run the full reporting suite: summary, table, and all charts.

        Returns a dict with the report object, summary table, and chart
        file paths, for convenient use by main.py.
        """
        summary = self.generate_summary(structured_df)
        table = self.build_summary_table(structured_df)
        chart_paths = {
            "entity_type_bar": self.plot_entity_type_bar_chart(structured_df),
            "category_pie": self.plot_category_pie_chart(structured_df),
            "sensitivity_bar": self.plot_sensitivity_bar_chart(structured_df),
        }
        return {
            "summary": summary,
            "summary_table": table,
            "chart_paths": chart_paths,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from detectionsystem import DataLoader
    from preprocessing import preprocess_dataset
    from entity_detector import EntityDetector
    from classifier import classify_entities
    from filter_engine import filter_and_structure

    raw_df = DataLoader("data/demo_input.csv").load()
    clean_df, _ = preprocess_dataset(raw_df)

    # Note: requires `python -m spacy download en_core_web_sm`.
    detector = EntityDetector()
    entities = detector.detect_all(clean_df)
    classified = classify_entities(entities)
    structured_df = filter_and_structure(clean_df, classified)

    reporter = ReportGenerator(output_dir="outputs")
    results = reporter.generate_all(structured_df)

    print("\n=== SUMMARY REPORT ===")
    print(results["summary"])

    print("\n=== SUMMARY TABLE (Category x Sensitivity) ===")
    print(results["summary_table"])

    print("\n=== CHARTS SAVED ===")
    for name, path in results["chart_paths"].items():
        print(f"  {name}: {path}")
