# Diabetes Screening – Clinician Workspace

This project screens a patient for diabetes, and also hypertension. It combines machine-learning models on the patient's measurements, clinical NLP on the clinician's free-text notes, and an LLM that writes a doctor-style assessment report in plain text.

## Run

```powershell
pip install -r requirements.txt
python -m src.train        # trains every model and writes reports/metrics.md (one-off, ~20-30 min on CPU)
python app.py              # open http://127.0.0.1:5000
```

The LLM needs `GROQ_API_KEY` set in the environment. The default model is `openai/gpt-oss-120b`. To use any other OpenAI-compatible endpoint, set `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `LLM_MODEL`. Without an LLM, the app still works: it falls back to the rule-based NLP extractor and a template report.
The patient name and ID are never sent to the LLM.

## GUI (as specified in Updates.docx)
Everything happens on **one screen**: the patient bar at the top (New patient, Save draft, Assess or Ctrl+Enter), the entry form on the left and the results on the right (tabs: Summary, Notes review, Prescription, Report, My activity). If a detail is edited after assessing, the results side says so and offers Re-assess. The numbered steps below describe the content; they are no longer separate pages.

0. **Doctor selection.** The first page lists doctors (name, specialty and ID), seeded with mock profiles and kept in `data/clinic.db`. *Manage doctors* on the same page adds a doctor (a new ID is assigned) or removes one (they can no longer sign in, but their name stays on patients they already assessed). Pick one and click *Open workspace*. There is no login. The chosen doctor appears in the header, with *Switch doctor*, and is used as the prescriber.
1. **Screening.** Patient identification, then fields 01–13: personal history, medications, family history, measurements with automatic BMI, vision, lower limbs, advice and follow-up. Also Save draft and Continue to processing.
   - **Added fields:**
     - Sex. When filled in, it overrides the notes; if the two disagree, a warning is shown.
     - Pregnancy status, shown only for women.
     - Known drug allergies.
     - Optional fasting glucose, HbA1c and eGFR. The document names fasting glucose and HbA1c as attributes, and eGFR is needed for safe metformin and SGLT2 prescribing.
   - **BMI** updates live as weight and height are typed. It shows the WHO and Asian categories, reads a height like 1.62 as metres (162 cm), and explains when it can't be calculated.
2. **AI processing.** Shows the record that was received and the progress of each module: data validation and missing-data handling, BMI, clinical NLP extraction, feature preparation, models, and the report.
3. **Assessment.** Calculated BMI, the hypertension assessment, the diabetes assessment (with the score from every model), and the NLP extraction review, where the clinician can verify the extracted features and re-run the assessment. Also Explainable AI (**SHAP and LIME are both computed and tested against the model for every patient; the one that matches the model better is shown**, with a SHAP-vs-LIME comparison table; see `reports/xai_comparison.md`, where SHAP won for 60 of 60 patients), an **editable prescription** (change medicine, dose, frequency, timing and duration, add or remove medicines, edit advice and investigations) with a **follow-up** section (review interval, next-visit date and instructions for the patient), and the **LLM clinical report in text form**, which can be copied, downloaded as .txt, or **downloaded as a formatted PDF** (patient details, doctor, measurements, assessment summary, model scores, contributing factors (SHAP or LIME, whichever was selected), follow-up, the full report, and the prescription exactly as the clinician edited it, marked DRAFT until approved). A sample is in `reports/sample_report_patient_A.pdf`.

4. **My activity** (a separate box below the workspace). It shows how many patients the selected doctor has seen and how many prescriptions they have approved, by day (last 14 days), by week (last 8 weeks) and by month (last 6 months). A patient counts as seen when an assessment completes. A prescription counts when the doctor approves it, either by printing it or by downloading the PDF with approval ticked. Each patient counts once per doctor per day. The log is kept in `data/activity.db` (SQLite, not committed).

5. **Locked results per patient.** Once a patient is assessed, the assessment is locked (saved in `data/clinic.db` against the patient ID and a fingerprint of the clinical inputs). Going back to the form to check it, reloading the page (the current patient is restored) or pressing Assess again shows the *same* result, prescription and explanation; nothing is re-run. Name, region, advice and follow-up are not clinical inputs, so editing them never changes the result. If a clinical field is changed, the workspace says so and only runs a new assessment after the doctor confirms. A new patient always gets a fresh assessment. LLM answers are kept per patient, so re-assessing the same patient reads unchanged notes the same way. The doctor's **edited prescription** (medicines, advice, investigations, follow-up, approval) is saved automatically with the assessment and restored with it.
6. **Region.** Patient identification has State, District / city and Area / town / village (with suggestions). Region is used only for the dashboard and the PDF.
7. **Hospital dashboard** (`/dashboard`, linked from the workspace header). It shows the current assessment of every patient: totals, diabetes and hypertension risk, patients by state → district → area (click to drill down), screenings over time, risk by age group, patients per doctor, a region summary table and recent patients (no names). Filters: period, condition, state, district, doctor, sex, age group. It updates live: it checks for new or changed assessments every few seconds, and immediately when an assessment finishes in another tab.
   - To preview it with sample data: `python -m src.seed_demo` adds 80 synthetic patients, marked DEMO- and run through the real models. `python -m src.seed_demo --clear` removes them; real patients are never touched.

## Models (all mandatory ones are included)
| Model | Data |
|---|---|
| Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM (+ KNN, NB, LDA, GB, AdaBoost, ExtraTrees, MLP, HistGB) | Pima, DiaBD, and the combined "general" dataset |
| TF-IDF + SVM (NLP baseline) | Clinical notes |
| BioBERT embeddings + classifier | Clinical notes (`dmis-lab/biobert-base-cased-v1.1`) |
| Hybrid XGBoost: structured + NLP-extracted + BioBERT features | Primary diabetes model in the app |
| XGBoost hypertension model | DiaBD `hypertensive` |

For a walkthrough of how everything fits together, see `docs/HOW_IT_WORKS.md`. For results, see `reports/metrics.md`. For the dataset analysis, similar attributes, NLP tasks and other datasets, see `reports/dataset_report.md`.

## Missing values
Missing values are never just dropped or filled with a constant. The pipeline:
1. Converts disguised missing values to NaN.
2. Adds missing-indicator columns.
3. Fills gaps with MICE (iterative model-based imputation), fitted on the training data only.
4. Lets XGBoost handle NaN natively; it is trained with masked copies of the data.
5. Abstains when the required inputs are absent. Details are in the dataset report.

## Layout
```
app.py                 Flask server
templates/index.html   GUI
src/preprocess.py      cleaning, harmonisation, MICE
src/nlp_extract.py     rule-based clinical NLP (negation, meds, family, labs)
src/notes.py           note generator used to train the text models
src/text_models.py     BioBERT embeddings
src/llm.py             LLM extraction + clinician report
src/inference.py       end-to-end assessment logic
src/prescription.py    formulary-checked prescription drafting
src/report_pdf.py      PDF export of the report
src/doctors.py         doctor directory (seeded mock profiles; add / remove from the sign-in page)
src/activity.py        per-doctor activity log and day/week/month summary
src/store.py           saved assessments (stable results), edited prescriptions, LLM answer cache, dashboard data
src/explain.py         SHAP (exact TreeSHAP from XGBoost) + LIME, compared per patient; `python -m src.explain` writes reports/xai_comparison.md
src/seed_demo.py       demo patients for previewing the dashboard
templates/dashboard.html  hospital dashboard
src/train.py           training + evaluation
```

This tool is decision support only. Every output must be verified by a clinician.
