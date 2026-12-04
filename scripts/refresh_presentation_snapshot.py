from pathlib import Path
from pptx import Presentation

PPTX = Path("Task1_Restaurant_Rating_Presentation.pptx")
if not PPTX.exists():
    raise SystemExit(f"Missing source presentation: {PPTX}")

prs = Presentation(str(PPTX))
changes = []


def replace_paragraph(slide_no: int, old: str, new: str) -> None:
    slide = prs.slides[slide_no - 1]
    old_matches = []
    new_matches = []
    for shape in slide.shapes:
        if not getattr(shape, "has_text_frame", False):
            continue
        for paragraph in shape.text_frame.paragraphs:
            text = paragraph.text
            if old in text:
                old_matches.append((paragraph, text))
            if new in text:
                new_matches.append((paragraph, text))

    # A successful prior run may already have updated the deck. Treat that as
    # verified state so reruns are safe and do not fail on missing old text.
    if not old_matches and len(new_matches) == 1:
        changes.append((slide_no, old, new))
        return
    if len(old_matches) != 1 or new_matches:
        raise RuntimeError(
            f"Slide {slide_no}: expected exactly one old match or one already-updated match "
            f"for {old!r}; found old={len(old_matches)}, new={len(new_matches)}"
        )

    paragraph, original = old_matches[0]
    updated = original.replace(old, new)
    if paragraph.runs:
        paragraph.runs[0].text = updated
        for run in paragraph.runs[1:]:
            run.text = ""
    else:
        paragraph.add_run().text = updated
    changes.append((slide_no, old, new))


replace_paragraph(6, "Winner (by Validation RMSE): LightGBM.", "Refresh-run winner (by Validation RMSE): XGBoost.")
replace_paragraph(6, "Held-out Test R²: 0.6674 | Test RMSE: 0.3160.", "Refresh-run Test R²: 0.6712 | Test RMSE: 0.3141.")
replace_paragraph(6, "Held-out Test R²: 0.5804 (strongest in known cities; lower in unseen cities).", "Refresh-run Test R²: 0.5813 | Test RMSE: 0.3545 (unseen-city performance is lower).")
replace_paragraph(6, "Test RMSE: 0.2772).", "Refresh-run Test RMSE: 0.2771).")
replace_paragraph(2, "We separate already-rated venues from brand-new pre-launch venues (which have no customer votes yet) so forecasts match real business use cases.", "We separate rated venues from a no-Votes cold-start proxy. This tests prediction without customer engagement data; it is not a separately validated sample of newly opened restaurants.")
replace_paragraph(2, "New Restaurant Launch Planning: Estimate likely quality tier before opening using Track C (no customer votes required).", "Pre-Launch Scenario Analysis: Estimate a likely quality tier without Votes using Track C, a no-Votes proxy rather than a separately validated new-opening cohort.")
replace_paragraph(6, "Track C: Pre-Launch Cold-Start", "Track C: No-Votes Cold-Start Proxy")
replace_paragraph(6, "Scope: Rated restaurants WITHOUT Votes (for new openings).", "Scope: Rated restaurants WITHOUT Votes; a proxy for pre-launch inference, not a cohort of verified new openings.")
replace_paragraph(10, "Cross-Platform CI: Verified on Linux (Python 3.11 & 3.12) and Windows.", "CI: Linux verified on Python 3.11 & 3.12; Windows lockfile provided (Windows CI not run).")

replace_paragraph(
    7,
    "Model benchmark comparison across Tracks A, B, and C alongside deep learning convergence curves.",
    "Frozen benchmark comparison across Tracks A, B, and C; December 4 refresh-run candidates are reported on slide 6 and in README.md.",
)
replace_paragraph(
    8,
    "refresh-run XGBoost candidate (the deployed artifact remains frozen LightGBM)",
    "frozen deployed LightGBM model; the refresh-run candidate is XGBoost",
)
replace_paragraph(9, "Track B R² = 0.6195; Track C R² = 0.5275", "Track B pooled OOF R² = 0.6198 ± 0.0039; Track C pooled OOF R² = 0.5285 ± 0.0031")
replace_paragraph(9, "Rated R² = 0.4068 ± 0.1582", "fold-macro R² = 0.4068 ± 0.1582; pooled OOF R² = 0.4537")
replace_paragraph(10, "9. Live Web Application & Production-Oriented Safeguards", "9. Live Web Application & Deployment Safeguards")
replace_paragraph(10, "Track B (LightGBM): 3.81 / 4.9", "Frozen deployed Track B (LightGBM) example: 3.81 / 4.9")
replace_paragraph(10, "Track C (Cold-Start XGBoost): 3.87 / 4.9", "Frozen deployed Track C (XGBoost) example: 3.87 / 4.9")
replace_paragraph(10, "Track A (Full Dataset XGBoost): 3.82 / 4.9", "Frozen deployed Track A (XGBoost) example: 3.82 / 4.9")

if len(changes) != 17:
    raise RuntimeError(f"Expected 17 edits, applied {len(changes)}")

prs.save(str(PPTX))
check = Presentation(str(PPTX))
all_text = "\n".join(
    p.text for slide in check.slides for shape in slide.shapes
    if getattr(shape, "has_text_frame", False) for p in shape.text_frame.paragraphs
)
required = [
    "Refresh-run winner (by Validation RMSE): XGBoost.",
    "Refresh-run Test R²: 0.6712 | Test RMSE: 0.3141.",
    "We separate rated venues from a no-Votes cold-start proxy.",
    "Track C: No-Votes Cold-Start Proxy",
    "a proxy for pre-launch inference, not a cohort of verified new openings.",
    "CI: Linux verified on Python 3.11 & 3.12; Windows lockfile provided (Windows CI not run).",
    "Refresh-run Test R²: 0.5813 | Test RMSE: 0.3545",
    "Frozen benchmark comparison across Tracks A, B, and C",
    "frozen deployed LightGBM model; the refresh-run candidate is XGBoost",
    "Track B pooled OOF R² = 0.6198 ± 0.0039",
    "pooled OOF R² = 0.4537",
    "Frozen deployed Track B (LightGBM) example: 3.81 / 4.9",
]
missing = [x for x in required if x not in all_text]
if missing:
    raise RuntimeError(f"Post-save verification failed: {missing}")
print(f"Updated and verified {len(changes)} text edits in {PPTX}")
