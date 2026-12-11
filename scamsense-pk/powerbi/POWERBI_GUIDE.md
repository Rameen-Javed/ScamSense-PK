# Power BI guide (build the .pbix in Power BI Desktop)
Power BI files cannot be generated from code, so follow this ~1 hour recipe.

## 1. Load data (Get Data > Text/CSV) from `powerbi/data/`
`messages_enriched.csv`, `class_distribution.csv`, `keyword_frequency.csv`, `top_terms_logreg.csv`,
`model_metrics.csv`, `class_metrics.csv`, `confusion_matrix.csv`, `predictions.csv`, `dataset_audit.csv`, `scam_type_distribution.csv`, `language_metrics.csv`.
Power Query steps to mention in the report: promote headers, set `has_url`/`has_phone` to Whole Number,
add a column `Contains Link = if [has_url]=1 then "Yes" else "No"`, rename columns to friendly names.

## 2. Model (Model view)
No relationships are strictly needed. Optional: a small `Models` table (Logistic Regression, Linear SVM, Random Forest)
related to `model_metrics[model]` and `predictions[model]` so one slicer filters both.

## 3. DAX measures
```DAX
Total Messages = COUNTROWS(messages_enriched)
Scam Messages  = CALCULATE([Total Messages], messages_enriched[label] <> "ham")
Scam Rate %    = DIVIDE([Scam Messages], [Total Messages])
Link Rate %    = DIVIDE(CALCULATE([Total Messages], messages_enriched[has_url]=1), [Total Messages])
Phone Rate %   = DIVIDE(CALCULATE([Total Messages], messages_enriched[has_phone]=1), [Total Messages])
Prediction Accuracy = DIVIDE(SUM(predictions[correct]), COUNTROWS(predictions))
Avg Confidence = AVERAGE(predictions[confidence])
Errors = COUNTROWS(FILTER(predictions, predictions[correct]=0))
```

## 4. Pages and visuals
| Page | Visuals |
|---|---|
| 1. Overview / EDA | **Data audit cards from `dataset_audit` (raw rows, duplicates, unique templates)**; bar of scam types (`scam_type_distribution`); column chart of messages by `language` and label; KPI cards (Total Messages, Scam Rate %, Link Rate %, Phone Rate %); donut of `class_distribution` by label; clustered bar: Contains Link by label; histogram-style column of message `length` by label; slicer: label, dataset |
| 2. Scam signals | Bar: top keywords (`keyword_frequency`, Top N = 15) with slicer on label; bar of `top_terms_logreg` by class; scatter `keyword_count` vs `length` |
| 3. Model results | Clustered bar of `language_metrics` (F1 by English / Roman Urdu / Urdu); table of `model_metrics` (accuracy, macro F1, scam recall); clustered column comparing models by eval (test vs Roman Urdu); matrix visual for `confusion_matrix` (rows actual, columns predicted, values count, conditional formatting); slicers: model, eval |
| 4. Error analysis | Table of wrong predictions (filter `correct = 0`) with text, actual, predicted, confidence; bar of errors by model; card Errors |

Use titles with units, e.g. "Messages by class (count)". Save as `powerbi/ScamSensePK.pbix`, export screenshots to `screenshots/`.
