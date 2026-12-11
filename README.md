# Task 04 — Capstone: End-to-End Telco Customer Churn Prediction

## Project overview

This project continues the same prediction problem used in Tasks 01–03: **Telco Customer Churn**. The target is `Churn Label` (`No = 0`, `Yes = 1`).

The notebook takes raw CSV data through target preparation, a stratified train/test split, row-level feature engineering, preprocessing, model selection, final evaluation, error analysis, and a sample prediction. The final estimator is a scikit-learn `Pipeline`, so the same feature engineering, imputation, scaling, and categorical encoding are applied during training and prediction.

## What is included

- `task04_capstone_telco_churn.ipynb` — the end-to-end runnable notebook.
- `src/telco_churn.py` — row-level feature engineering function used inside the saved pipeline.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes raw customer data and generated artifacts from Git by default.

## Dataset

Use the same public Telco Customer Churn CSV used in Tasks 01–03. The notebook looks for common filenames such as:

- `telco.csv`
- `telco[1].csv`
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`

Place the CSV beside the notebook, or upload it when prompted in Google Colab. **Do not commit the raw customer-level dataset to a public repository unless you have confirmed that redistribution is permitted.**

The expected target column is `Churn Label`, with values `Yes` and `No`. The notebook checks for this column and stops with a clear error if it is absent.

## Run locally

1. Download or clone this repository.
2. Put the Telco CSV in the repository root (beside the notebook).
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start Jupyter:

   ```bash
   jupyter notebook
   ```

6. Open `task04_capstone_telco_churn.ipynb` and choose **Kernel → Restart & Run All**.

## Run in Google Colab

1. Upload or open the notebook from the repository.
2. Make sure the repository's `src` folder is available in the Colab working directory. One way is to clone your repository in a cell:

   ```python
   !git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
   %cd YOUR_REPOSITORY
   ```

3. Upload the CSV when the notebook requests it, or place it in the repository working directory.
4. Run all cells from top to bottom.

## Method

- A stratified 80/20 train/test split is created with `random_state=42`, matching the split strategy used in the earlier tasks.
- Customer identifiers and columns that directly reveal churn outcomes are excluded from model inputs. `Satisfaction Score` is also excluded in this capstone because its measurement timing may be close to churn and could introduce temporal leakage.
- Row-level engineered features include `num_addon_services`, `no_protection`, `avg_charge_per_month`, `charge_vs_history`, `is_new_customer`, `tenure_group`, `month_to_month`, and `charge_per_service`.
- Median/mode imputation, scaling, and one-hot encoding are fitted inside the scikit-learn pipeline using training folds only.
- `HistGradientBoostingClassifier` is tuned with `RandomizedSearchCV` using training data only and PR-AUC (`average_precision`) as the selection metric.
- The final pipeline is evaluated once on the untouched test set. The notebook reports PR-AUC, ROC-AUC, F1, recall, precision, and accuracy.
- Error analysis separates false positives from false negatives and displays representative misclassified rows using a row reference rather than a customer identifier.

## Error analysis

The notebook reports:
- the number of false positives (predicted churn, actual non-churn);
- the number of false negatives (missed churners);
- sample misclassified cases with predicted churn probabilities and selected input features.

False negatives may represent customers who churn but are not flagged. False positives may lead to unnecessary retention outreach. The business cost of these two error types may differ; the default classification threshold remains 0.50 in this project.

## Assumptions and limitations

1. The label `Churn Label` correctly represents the outcome for each row.
2. The selected input fields are available at the time a real prediction would be made. This assumption should be checked against the operational data collection process.
3. `Satisfaction Score` and direct churn outcome fields are excluded to reduce the risk of leakage. Other fields should also be checked for their measurement timestamps before deployment.
4. A random stratified split is used. If the goal is to predict future churn, a chronological/time-based validation is more realistic.
5. The search explores only a finite set of hyperparameter combinations; it does not guarantee a global optimum.
6. The decision threshold remains 0.50. Changing it may improve recall or precision but should be decided using business costs and validation data, not by repeatedly inspecting the final test set.
7. The project uses one dataset. Performance may differ on another customer population or in a later time period.
8. Model scores are estimates, not guarantees. The final test score and the distribution of errors should be reviewed before any real-world use.

## Reproducibility and outputs

- Random state: `42`.
- Test size: `20%`.
- Cross-validation used for tuning: 3-fold `StratifiedKFold`, shuffled with random state `42`.
- The final test set is evaluated once after model selection.
- After running the notebook, the model is saved to `models/telco_churn_pipeline.joblib`.
- Error-analysis output is saved to `outputs/test_error_analysis.csv`.

The notebook prints the actual metrics obtained from the CSV you run. Fill the final findings section in the notebook and update this README with those observed results before submitting.

## GitHub submission checklist

- [ ] Run the notebook from the first cell to the last without errors.
- [ ] Confirm the output includes final test metrics, a confusion matrix, false-positive/false-negative analysis, and a sample prediction.
- [ ] Add the actual results to the README; do not invent or copy scores from a different run.
- [ ] Do not upload the raw CSV or customer-level error file unless you are permitted to share them.
- [ ] Push the notebook, `src/`, `requirements.txt`, and README to a **public** GitHub repository.
- [ ] Open the repository URL in a private/incognito browser window to check that it is publicly accessible.
- [ ] Submit the repository URL in the internship portal.
