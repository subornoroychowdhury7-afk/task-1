# Evaluator Demo Recording Script

**Target length:** 2.5–3.5 minutes  
**Live application:** https://task001.streamlit.app/  
**Repository:** https://github.com/subornoroychowdhury7-afk/task-1

This is a recording guide. Do not imply a video exists until you record it and add its public URL to the README.

## Before recording

1. Open the live Streamlit app and the GitHub repository in separate browser tabs.
2. In the repository root, run:
   ```bash
   python scripts/create_demo_batches.py --rows 500
   ```
3. Confirm that these files were created locally:
   - `demo_data/stable_batch_500.csv`
   - `demo_data/controlled_shift_batch_500.csv`
4. Keep the generated CSVs local; they are derived from the supplied task dataset and are not committed by this script.
5. Check that the live app is healthy and all three artifacts show compatible/integrity-verified status before recording.

## Recording sequence

| Time | Show | What to say |
| --- | --- | --- |
| 0:00–0:20 | Project title, task objective, live app | “This project predicts restaurant ratings and evaluates three distinct inference scenarios rather than presenting one metric as suitable for every use case.” |
| 0:20–0:55 | Track B single prediction | Explain that Track B is the primary rated-quality benchmark and uses Votes because it is available for already-rated restaurants. Show a prediction and its input validation. |
| 0:55–1:20 | Track C single prediction | Select Track C and explain that it excludes Votes for pre-launch/cold-start use. Do not describe a single prediction as proof of accuracy. |
| 1:20–1:40 | Track A | Explain that it includes unrated restaurants and that its high R² partly reflects the rated/unrated regime separation. |
| 1:40–2:05 | Model benchmarks and SHAP | Show the Track B comparison and feature-importance view. State that SHAP describes model associations, not causal effects. |
| 2:05–2:45 | Batch CSV and drift monitoring | Upload the 500-row stable batch, then the controlled-shift batch. Explain that the second file deliberately changes Votes and City to test whether PSI monitoring responds. Explicitly call it a synthetic stress test, not naturally observed production drift. |
| 2:45–3:15 | GitHub README and Actions | Show baseline comparison, geographic validation caveat, validation scope, test suite and successful CI run. |

## Batch demo notes

- Use `stable_batch_500.csv` with Track B to demonstrate ordinary batch scoring.
- Use `controlled_shift_batch_500.csv` with Track B to demonstrate controlled drift alerts.
- For Track C, remove the `Votes` column from a copy of the stable CSV before uploading; Track C is designed not to require Votes.
- Do not use a three-row sample to make statistical claims about drift.
- Do not claim the controlled-shift CSV proves model degradation. PSI indicates a distribution change; it does not measure prediction error or establish that the model is inaccurate.

## Closing statement

“The project includes a leakage-aware training pipeline, separate rated-quality and cold-start models, grouped and geographic validation, saved-artifact checks, automated CI, and a deployed inference dashboard. Its main limitation is that the supplied dataset has no timestamp or separate external validation source, so temporal and external generalization remain future work.”

## After recording

- Upload the recording to a location evaluators can access without requesting permission.
- Watch the complete upload once to verify audio, legibility, and that no secrets or personal information are visible.
- Replace the video placeholder in README.md with the final public URL.
