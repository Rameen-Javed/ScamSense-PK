# ScamSense PK - SMS & WhatsApp Scam Detection
Data Science CCA | Air University, Kamra Campus | BSCS-F23 (VII) | Instructor: Sir Mustajab Hussain
Team: Rameen Javed (235117), Areeba Khalid (235159), Aleena Wahab (235168)

Classifies a pasted message as **ham or spam/scam** (works with ham/spam/smishing labels too) using TF-IDF (word + character n-grams) and three
permitted algorithms: **Logistic Regression, Linear SVM, Random Forest**. Out-of-domain check on Roman Urdu messages.
Results are exported to Power BI.

## Folder map
| Folder | What is inside |
|---|---|
| `src/` | `common.py` (cleaning, loaders), `train.py` (tune, evaluate, export), `make_sample_data.py` (synthetic test data) |
| `app/` | `streamlit_app.py` - the message checker |
| `data/` | put the two real datasets here (see below) |
| `powerbi/` | `POWERBI_GUIDE.md` + `data/` (CSV exports) + your `.pbix` |
| `report/` | `REPORT_DRAFT.md` (14 required sections + CCA matrix) |
| `slides/` | `SLIDES_OUTLINE.md` |
| `models/` | trained models (created by `train.py`) |

## Run it
```bash
pip install -r requirements.txt
# 1. Download the data (cite both in the report)
#    Pak Spam Guard (github.com/Izazaqsa/Pak-Spam-Guard)
#      file expanded_pakistan_spam_dataset_10k.csv   -> data/expanded_pakistan_spam_dataset_10k.csv
#    Zenodo "Roman Urdu Phishing SMS" (1,000 msgs) -> data/roman_urdu.csv   (csv or xlsx)
# 2. Train + evaluate + export Power BI files
python src/train.py --main data/expanded_pakistan_spam_dataset_10k.csv --ru data/roman_urdu.csv
# 3. Launch the app
streamlit run app/streamlit_app.py
```
No data yet? `python src/make_sample_data.py` then train on `data/sample/*` - **synthetic, for testing only**.

If a loader complains about column names or labels, the error message tells you which dictionary to edit in `src/common.py`.

## Design notes
- Split first (80/20 stratified), tune with 5-fold CV on the training part only, test set used once at the end.
- **Dataset audit:** the Pak Spam Guard file has 9,300 rows, but 3,329 are exact duplicates and the rest are mostly the same templates with different numbers. After cleaning, about 370 unique templates remain. Duplicates are removed *before* splitting so the test set cannot contain copies of training messages (see `powerbi/data/dataset_audit.csv`).
- Columns `scam_type` and `language` are kept for Power BI slicing; per-language test results go to `language_metrics.csv`.
- Final model is chosen by CV macro-F1, not by test score.
- Naive Bayes was dropped from the proposal because it is not in the permitted algorithm list.

## Links
Report PDF: _add_ | Power BI: `powerbi/ScamSensePK.pbix` | Live app (optional): _add_
