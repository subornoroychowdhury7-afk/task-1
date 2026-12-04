# Dataset provenance and usage record

## Dataset used by this repository

| Field | Recorded value |
|---|---|
| Repository file | `Dataset .csv` |
| Task context | Cognifyz Technologies Machine Learning Internship — Task 1 |
| Supplied task-file shape | 9,551 rows × 21 columns before project-specific QA-row removal |
| Task-supplied provider | Cognifyz Technologies |
| Public upstream reference | [Zomato Restaurants Data — Shruti Mehta (Kaggle)](https://www.kaggle.com/datasets/shrutimehta/zomato-restaurants-data) |
| Exact upstream revision / download date | Not independently recorded |
| Byte-for-byte identity with Kaggle file | Not verified |
| Observation timestamp in data | None |
| Data license / redistribution grant from task provider | Not established by this repository |

## Provenance assessment

The task-provided CSV has 9,551 rows and 21 columns. Its schema and dimensions match the public Kaggle dataset titled **Zomato Restaurants Data** by Shruti Mehta. Cognifyz supplied the file for this internship task. The Kaggle page is therefore recorded as a likely upstream/reference dataset, not as proof that the supplied file is byte-identical to a particular Kaggle release.

The project does not claim to have collected the records directly from Zomato, to own the underlying restaurant data, or to have received a general redistribution or commercial-use grant. The exact upstream file revision and acquisition date were not included with the task file and have not been independently established.

## Rights and reuse boundary

- The repository's MIT license applies to first-party project code, tests, application code, and documentation only.
- It does not relicense the CSV, Zomato-originated content, trademarks, or other third-party material.
- The fact that Cognifyz supplied the CSV for an internship exercise does not by itself establish permission for unrelated redistribution, sublicensing, or commercial use.
- Before reusing or redistributing the CSV outside the assignment context, check the current Kaggle dataset card, any applicable original-source terms, and the task provider's written terms. Do not infer rights from a third-party mirror or from the repository's MIT license.
- If the data cannot be redistributed under the applicable terms, remove the CSV from public distribution and provide authorized acquisition instructions while preserving the expected local filename for reproducibility.

## Dataset age and analytical scope

The dataset is a historical snapshot and contains no observation date. Model metrics describe performance on this supplied snapshot and the project's documented splits; they do not establish current restaurant ratings, current prices, temporal generalization, or performance on a separately collected external dataset. The README and presentation should retain these limitations whenever results are summarized.

## Reproducibility controls

1. Keep the task-provided input unchanged unless a replacement is explicitly versioned.
2. Record the source, acquisition date, file hash, and permission status whenever a new authorized copy is received.
3. If the CSV is replaced or materially transformed, rerun the complete evaluation workflow and regenerate reports before publishing new metrics.
4. Do not describe a matching schema as proof of identical provenance.
