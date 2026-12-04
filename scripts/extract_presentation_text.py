"""Extract editable slide text for a reviewable presentation audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation


def extract_presentation_text(source: Path) -> str:
    presentation = Presentation(source)
    sections = [f"# Presentation text audit: {source.name}", "", f"Slide count: {len(presentation.slides)}", ""]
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
    if "Slide count:" not in text:
        raise RuntimeError("Presentation text extraction did not produce a valid audit")
    args.output.write_text(text, encoding="utf-8")
    print(f"Extracted editable text from {args.input} to {args.output}")


if __name__ == "__main__":
    main()
