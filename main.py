"""
main.py

Module 7 of the Sensitive Information Detection and Data Structuring System.

Responsibility:
    Orchestrate the full pipeline end-to-end:

        Load Data -> Preprocess -> Detect Entities -> Classify -> Filter
        -> Generate Reports -> Export Results

    Exports:
        outputs/detected_sensitive_data.csv  -- full structured entity table
        outputs/cleaned_dataset.csv          -- preprocessed input dataset
        outputs/summary_report.csv           -- category x sensitivity table
        outputs/entity_type_counts.png       -- bar chart (via report_generator)
        outputs/category_distribution.png    -- pie chart
        outputs/sensitivity_distribution.png -- bar chart

Design notes:
    - Each phase is wrapped so a failure produces a clear, attributable
      error ("Phase 1 (data loading) failed: ...") rather than an
      unattributed traceback from deep inside some other module.
    - The spaCy model dependency is checked up front, before any data
      processing starts, so a missing model fails fast with installation
      instructions rather than after several minutes of regex/lexicon work.
    - This script is intentionally a thin orchestrator: all real logic
      lives in the individual phase modules, which remain independently
      testable and reusable outside this pipeline.

Folder structure expected:
    project/
      data/
        demo_input.csv
      outputs/              (created automatically if missing)
      detectionsystem.py
      preprocessing.py
      entity_detector.py
      classifier.py
      filter_engine.py
      report_generator.py
      main.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when a named pipeline phase fails, with the phase identified
    in the message so failures are always attributable."""


def _run_phase(phase_name: str, fn, *args, **kwargs):
    """Run a phase function, wrapping any exception with phase context."""
    try:
        logger.info("Starting %s", phase_name)
        result = fn(*args, **kwargs)
        logger.info("Completed %s", phase_name)
        return result
    except Exception as e:
        raise PipelineError(f"{phase_name} failed: {e}") from e


def check_spacy_model_available(model_name: str = "en_core_web_sm") -> None:
    """Pre-flight check: confirm spaCy and the required model are
    installed before any data processing begins. Fails fast with
    actionable instructions rather than partway through entity detection.
    """
    try:
        import spacy
    except ImportError:
        raise PipelineError(
            "spaCy is not installed. Run: pip install spacy"
        )
    try:
        spacy.load(model_name)
    except OSError:
        raise PipelineError(
            f"spaCy model '{model_name}' is not downloaded. Run:\n"
            f"    python -m spacy download {model_name}\n"
            f"then re-run this pipeline."
        )


def run_pipeline(
    input_path: str | Path = "data/demo_input.csv",
    output_dir: str | Path = "outputs",
    spacy_model: str = "en_core_web_sm",
    skip_spacy_check: bool = False,
) -> dict:
    """
    Run the full sensitive-information detection pipeline.

    Args:
        input_path: path to the source CSV.
        output_dir: directory for all exported files.
        spacy_model: spaCy model name for entity_detector.py's NER layer.
        skip_spacy_check: if True, skips the pre-flight spaCy model check.
            Only intended for environments testing the non-spaCy detectors
            in isolation; production runs should leave this False.

    Returns:
        dict with keys: 'structured_df', 'cleaned_df', 'summary_table',
        'summary', 'chart_paths', 'export_paths'.

    Raises:
        PipelineError: if any phase fails, with the failing phase named.
    """
    from detectionsystem import DataLoader
    from preprocessing import preprocess_dataset
    from entity_detector import EntityDetector
    from classifier import classify_entities
    from filter_engine import filter_and_structure
    from report_generator import ReportGenerator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not skip_spacy_check:
        _run_phase(
            "Pre-flight check (spaCy model)",
            check_spacy_model_available, spacy_model,
        )

    # Phase 1: Load
    raw_df = _run_phase(
        "Phase 1 (data loading)",
        lambda: DataLoader(input_path).load(),
    )

    # Phase 2: Preprocess
    cleaned_df, preprocessing_report = _run_phase(
        "Phase 2 (preprocessing)",
        preprocess_dataset, raw_df,
    )

    # Phase 3: Detect entities
    detector = _run_phase(
        "Phase 3 setup (loading spaCy model)",
        EntityDetector, spacy_model,
    )
    entities = _run_phase(
        "Phase 3 (entity detection)",
        detector.detect_all, cleaned_df,
    )

    # Phase 4: Classify
    classified = _run_phase(
        "Phase 4 (classification)",
        classify_entities, entities,
    )

    # Phase 5: Filter / structure
    structured_df = _run_phase(
        "Phase 5 (filtering and structuring)",
        filter_and_structure, cleaned_df, classified,
    )

    # Phase 6: Reports
    reporter = ReportGenerator(output_dir=output_dir)
    report_results = _run_phase(
        "Phase 6 (report generation)",
        reporter.generate_all, structured_df,
    )

    # Export
    export_paths = _run_phase(
        "Export",
        _export_results, structured_df, cleaned_df,
        report_results["summary_table"], output_dir,
    )

    logger.info("Pipeline completed successfully.")
    return {
        "structured_df": structured_df,
        "cleaned_df": cleaned_df,
        "summary": report_results["summary"],
        "summary_table": report_results["summary_table"],
        "chart_paths": report_results["chart_paths"],
        "export_paths": export_paths,
        "preprocessing_report": preprocessing_report,
    }


def _export_results(
    structured_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    summary_table: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the three required CSV exports to output_dir."""
    paths = {
        "detected_sensitive_data": output_dir / "detected_sensitive_data.csv",
        "cleaned_dataset": output_dir / "cleaned_dataset.csv",
        "summary_report": output_dir / "summary_report.csv",
    }
    structured_df.to_csv(paths["detected_sensitive_data"], index=False)
    cleaned_df.to_csv(paths["cleaned_dataset"], index=False)
    summary_table.to_csv(paths["summary_report"])

    for name, path in paths.items():
        logger.info("Exported %s -> %s", name, path)
    return paths


def main() -> int:
    """CLI entry point. Returns process exit code (0 success, 1 failure)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="Detect and classify sensitive information in a CSV file.")
    parser.add_argument("--input", default="data/demo_input.csv", help="CSV with Line Number and Text columns")
    parser.add_argument("--output-dir", default="outputs", help="Directory for CSV exports and charts")
    parser.add_argument("--spacy-model", default="en_core_web_sm", help="Installed spaCy NER model")
    args = parser.parse_args()

    try:
        results = run_pipeline(input_path=args.input, output_dir=args.output_dir, spacy_model=args.spacy_model)
    except PipelineError as e:
        logger.error("Pipeline aborted: %s", e)
        print(f"\nPIPELINE FAILED: {e}", file=sys.stderr)
        return 1

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(results["summary"])
    print("\n--- Summary table (Category x Sensitivity) ---")
    print(results["summary_table"])
    print("\n--- Exported files ---")
    for name, path in results["export_paths"].items():
        print(f"  {name}: {path}")
    for name, path in results["chart_paths"].items():
        print(f"  {name}: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
