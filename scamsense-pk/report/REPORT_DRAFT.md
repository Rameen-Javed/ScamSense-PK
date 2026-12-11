# ScamSense PK - Report draft (follow the 14 required sections; fill every [FILL] after running train.py)

## 1. Title page
ScamSense PK: SMS and WhatsApp Scam Detection | Air University, Kamra Campus | Department of Computer Science |
Data Science, BSCS-F23 (VII) | Instructor: Mustajab Hussain | Rameen Javed 235117, Areeba Khalid 235159, Aleena Wahab 235168 | Date: [FILL]

## 2. Abstract
Scam SMS and WhatsApp messages (fake prizes, bank and JazzCash/Easypaisa alerts, OTP theft) cause real financial loss in Pakistan.
We built a classifier that labels a message as ham, spam or smishing. Using the Pak Spam Guard dataset (9,300 raw rows, about 370 unique message templates after removing duplicates)
we compared Logistic Regression, Linear SVM and Random Forest on TF-IDF word and character features. The best model, [FILL],
reached macro-F1 [FILL] on a held-out test set and [FILL] scam recall on 1,000 Roman Urdu messages. A Streamlit app and a Power BI dashboard present the results.

## 3. Introduction
Background, motivation, intended users (ordinary phone users, students, elders' families), relevance. [FILL 1 paragraph; cite FIA cybercrime statistics if you find them]

## 4. Problem statement and objectives
**Problem.** People cannot easily tell scam messages from genuine ones. **Inputs:** message text. **Output:** ham vs spam/scam + confidence + reasons.
**Scope.** Pasted text only; the app never accesses private chats.
**Competing constraints.** Catch scams (recall) vs avoid false alarms (precision); English-trained data vs Roman Urdu messages; accuracy vs explainability.
**Measurable success criteria.** (a) macro-F1 >= 0.90 on the test set; (b) scam recall >= 0.90 on the Roman Urdu set; (c) response < 1 second; (d) working app and dashboard. [adjust to your real results honestly]

### 4.1 CCA justification
- **CCA1 Resource diversity:** 3-person team with split roles; two datasets from different sources and languages; Colab/Jupyter, scikit-learn, Streamlit, Power BI; free-tier compute limits.
- **CCA2 Interactions:** conflict between recall and precision, and between English training data and Roman Urdu spelling variation (resolved with character n-grams, class weights and a separate Roman Urdu test; record the experiment that shows it).
- **CCA4 Wider impacts:** privacy (no chat access, nothing stored), harm of false alarms and false safety, accessibility (plain-language warnings), residual risk (new scam styles).
- (Screen CCA3 and CCA5 too; claim them only if you have evidence.)

### 4.2 CCA evidence matrix (also place in Appendix)
| ID | Applicable | Specific justification | Evidence location |
|---|---|---|---|
| CCA1 | Yes | Team roles, 2 datasets, tools, free compute limits | Section 4.1; repo `README.md`; `requirements.txt` |
| CCA2 | Yes | Recall vs precision; English vs Roman Urdu; accuracy vs interpretability | Section 7 trade-off table; `powerbi/data/model_metrics.csv`; `src/train.py` (class_weight, char n-grams) |
| CCA3 | [FILL yes/no] | Word + character TF-IDF for Roman Urdu spelling variation; local scam-keyword signals | `src/train.py::make_pipe`; ablation [FILL] |
| CCA4 | Yes | Privacy, false alarms, accessibility, residual risk | Section 13; `app/streamlit_app.py` disclaimer |
| CCA5 | [FILL yes/no] | First time handling code-mixed text and out-of-domain evaluation | Section 10; lessons learned [FILL] |

## 5. Dataset description and preparation
Pak Spam Guard (https://github.com/Izazaqsa/Pak-Spam-Guard, file expanded_pakistan_spam_dataset_10k.csv): 9,300 rows; columns id, text, spam (ham/spam), scam_type, language (english / roman_urdu / urdu), url_present, url_harmful; English, Roman Urdu and Urdu script; bank, JazzCash/Easypaisa, BISP and job scams. **Audit finding:** 3,329 rows are exact duplicates and most others differ only in numbers, leaving ~370 unique templates. Training on all 9,300 rows would put copies of the same message in train and test and inflate scores, so we de-duplicated before splitting (evidence: `dataset_audit.csv`). This is our main CCA2/CCA5 story.
Zenodo Roman Urdu Phishing SMS (link, 1,000 rows, binary use: ham vs scam). Cleaning: lowercase, URL/phone/number tokens, symbol removal,
duplicate removal ([FILL] removed), no missing text. Encoding: TF-IDF (word 1-2 grams, char 2-5 grams). Split: 80/20 stratified (seed 42), 5-fold CV inside train.
No scaling needed for TF-IDF. Preprocessing is fit on training data only (inside the sklearn Pipeline).

## 6. EDA
Figures from Power BI page 1-2: class balance, message length, share with links/phone numbers, top suspicious keywords.
Implications: imbalance -> use class weights and macro-F1; links and urgency words are strong signals -> keep URL/phone tokens; Roman Urdu spelling varies -> character n-grams. [FILL with real findings]

## 7. Proposed methodology
Logistic Regression (interpretable, probabilities, strong text baseline), Linear SVM (strong for sparse text), Random Forest (non-linear comparison).
Naive Bayes from the proposal was removed (not a permitted algorithm). Note: the Pak Spam Guard README uses BernoulliNB; our work differs by using permitted models, a leakage-safe split and a Roman Urdu out-of-domain test. Hyperparameters tuned by GridSearchCV (C; trees/depth), scoring macro-F1.
| Decision | Option A | Option B | Chosen & why |
|---|---|---|---|
| Data volume | use all 9,300 rows | de-duplicate to ~370 templates | de-duplicate (no leakage; smaller but honest) |
| Metric | accuracy | macro-F1 / scam recall | macro-F1 (imbalance) |
| Features | word only | word + char | word + char (Roman Urdu) |
| Deployed model | highest score | most interpretable | [FILL] |

## 8. Workflow diagram
```mermaid
flowchart TD
  A[Mendeley SMS data + Roman Urdu data] --> B[Inspect, clean, remove duplicates]
  B --> C[80/20 stratified split]
  C --> D[Train set]
  C --> E[Test set - untouched]
  D --> F[Pipeline: TF-IDF word+char -> model]
  F --> G[5-fold CV tuning, macro-F1]
  G --> H{Best model by CV}
  H --> I[Final test evaluation]
  E --> I
  H --> J[Roman Urdu out-of-domain test]
  I --> K[CSV exports]
  J --> K
  K --> L[Power BI dashboard]
  H --> M[Saved model] --> N[Streamlit app: paste message -> label, confidence, reasons]
```
(Redraw this in draw.io/PowerPoint with your own labels for the PDF.)

## 9. Implementation and source code
Explain `clean_text`, `make_pipe`, the GridSearchCV loop, and `predict_with_conf` with short snippets from `src/`. GitHub: [FILL URL].

## 10. Results and evaluation
Tables from `model_metrics.csv` (test 3-class and Roman Urdu binary), confusion matrices, 5 correct and 5 wrong example predictions, error analysis,
limitations (dataset age, English-heavy, small Roman Urdu set, new scam styles). State whether each objective in Section 4 was met. [FILL]

## 11. Power BI visualizations
Screenshots of the 4 pages, data connections, Power Query steps, DAX measures (see `powerbi/POWERBI_GUIDE.md`), interpretation of 3-4 key findings. [FILL]

## 12. User interface screenshots
Home, scam example, Roman Urdu example, safe message, empty-input error. Save to `screenshots/`.

## 13. Conclusion and future work
Summary, limitations, wider impacts and safeguards (no storage, disclaimer, report-to-FIA advice). Future: larger Pakistani dataset, Urdu script support, WhatsApp share-sheet integration, active learning from user reports.

## 14. Repository, references and contributions
GitHub URL, optional live URL, dataset citations (Mendeley, Zenodo), scikit-learn, Streamlit. Contributions: [FILL one line per member].
