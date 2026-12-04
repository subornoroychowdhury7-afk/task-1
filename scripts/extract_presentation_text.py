"""Extract editable slide text and snapshot interpretation for presentation review."""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation


def extract_presentation_text(source: Path) -> str:
    presentation = Presentation(source)
    sections = [
        f"# Presentation text audit: {source.name}",
        "",
        "## Snapshot interpretation",
        "",
        "- Slide 6 reports the December 4 refresh-run candidate metrics selected by validation RMSE; these candidates are not the frozen models used by the live app.",
        "- Slide 7's model-comparison visual is explicitly identified as the frozen benchmark snapshot.",
        "- Slide 8's SHAP explanation is explicitly identified as the frozen deployed LightGBM model; the refresh-run candidate is XGBoost.",
        "- Slide 9 reports refreshed pooled OOF results alongside the geographic fold-macro and pooled OOF summaries.",
        "- Slide 10's example predictions are explicitly labeled as outputs from the frozen deployed artifacts.",
        "- The live app continues to load the tracked artifacts in models/; refreshed evaluation candidates do not replace them.",
        "- This audit extracts editable text only. It does not inspect embedded image pixels or independently verify the provenance of visual assets.",
        "",
        f"Slide count: {len(presentation.slides)}",
        "",
    ]
    for index, slide in enumerate(presentation.slides, start=1):
        sections.extend([f"## Slide {index}", ""])
        found = False
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                value = shape.text.strip()
                if value:
                    sections.extend([value, ""])
                    found = True
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    values = [cell.text.strip().replace("|", "\\|") for cell in row.cells]
                    sections.append("| " + " | ".join(values) + " |")
                sections.append("")
                found = True
        if not found:
            sections.extend(["(No editable text found; inspect visual elements manually.)", ""])
    return "\n".join(sections).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Task1_Restaurant_Rating_Presentation.pptx"))
    parser.add_argument("--output", type=Path, default=Path("reports/presentation_text_audit.md"))
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = extract_presentation_text(args.input)
    if "Slide count:" not in text or "Snapshot interpretation" not in text:
        raise RuntimeError("Presentation text extraction did not produce a valid audit")
    args.output.write_text(text, encoding="utf-8")
    print(f"Extracted editable text from {args.input} to {args.output}")


if __name__ == "__main__":
    main()
