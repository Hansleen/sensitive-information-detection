# Sensitive Information Detection System

A modular Python and natural language processing (NLP) project that identifies potentially sensitive information in unstructured text, classifies detections and generates structured reports. Developed during Hansleen Kaur's AI/ML internship in June–August 2026.

## What it does

- Combines regular expressions, spaCy named-entity recognition and fuzzy medical-term matching.
- Uses context to distinguish overlapping identifier patterns and flags ambiguous detections for review.
- Attempts to handle common OCR noise and spelling variants without discarding the original text.
- Categorizes detected entities as personally identifiable (PII), health (PHI), financial (PFI), or unknown information.
- Exports structured CSV tables, category and sensitivity summaries, and charts.

## Pipeline

```mermaid
flowchart LR
    A[CSV input] --> B[1. Validate / load]
    B --> C[2. Preprocess text]
    C --> D[3. Regex + spaCy + fuzzy detection]
    D --> E[4. Classify and assess risk]
    E --> F[5. Filter and structure]
    F --> G[6. Generate reports]
    G --> H[7. Export CSV and charts]
```

| Module | Responsibility |
| --- | --- |
| `detectionsystem.py` | Read and validate CSV input |
| `preprocessing.py` | Clean and normalize text |
| `entity_detector.py` | Detect candidate sensitive entities |
| `classifier.py` | Classify categories and rule-based risk |
| `filter_engine.py` | Structure detections and review flags |
| `report_generator.py` | Aggregate results and generate visual reports |
| `main.py` | Run the seven-stage pipeline |

## Quick start

Requires Python 3.10+ and the English spaCy model.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python main.py
```

The default input, `data/demo_input.csv`, contains six newly written, entirely fictional examples. The original input, annotation files and generated outputs are not included.

For your own **authorized** CSV file, use these column headers: `Line Number` and `Text`.

```bash
python main.py --input /path/to/authorized_input.csv --output-dir outputs
```

The output directory is excluded from version control.

## Evaluation

The original industrial-training report evaluated the detector on 80 synthetic text samples containing 181 labelled entities:

| Method | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Combined detector | 0.67 | 0.87 | 0.75 |
| Regex-only baseline | — | — | 0.71 |

These are historical results from the original evaluation, not measurements on the six-example demo in this repository. False positives from generic named-entity recognition and ambiguous identifiers remain important limitations.

## Testing

```bash
python -m unittest discover -s tests -v
```

The tests check CSV validation and preprocessing. The end-to-end smoke test runs on the synthetic example when all dependencies and the spaCy model are installed.

## Privacy and limitations

This is a prototype for detection and review, not a redaction tool or a production data-loss-prevention system. Its CSV outputs can contain original text and the matched sensitive values. Do not upload real personal, medical, or financial data, or generated outputs, to public repositories. Use authorized inputs in an appropriate environment and review the results manually; the rule-based risk label is not a compliance determination.
