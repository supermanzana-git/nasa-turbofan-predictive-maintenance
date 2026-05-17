# NASA Turbofan Predictive Maintenance

Machine learning project for binary predictive maintenance classification using the NASA C-MAPSS FD002 turbofan engine dataset.

## Objective

Predict whether each engine is in a healthy or critical state.

- `0`: Healthy
- `1`: Critical

An engine is labeled as critical when its Remaining Useful Life (RUL) is less than or equal to 30 cycles.

## Dataset

The project uses the FD002 subset of the NASA C-MAPSS turbofan degradation dataset.

Expected files:

```text
data/train_FD002.txt
data/test_FD002.txt
```

The dataset files are not included in this repository.

## Methods

The workflow includes:

- RUL calculation
- Binary target creation
- Operational condition clustering
- Sensor-based feature engineering
- Feature selection by collinearity
- Model comparison
- Threshold optimization
- GroupKFold cross-validation
- Cost-benefit analysis
- Kaggle submission generation

## Best Validation Results

Best model: Logistic Regression

| Metric | Value |
|---|---:|
| Accuracy | 0.9614 |
| Macro F1-score | 0.9266 |
| Critical Class F1-score | 0.8760 |
| Kaggle Public Score | 0.8813 |

## Project Structure

```text
.
├── data/
├── results/
├── src/
│   ├── config.py
│   ├── data_processing.py
│   ├── evaluation.py
│   ├── extra_analysis.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── plots.py
└── main_fd002.py
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main_fd002.py
```

The generated outputs will be saved in the `results/` folder.

## Main Outputs

The project generates:

- `validation_metrics.csv`
- `classification_report_best_model.txt`
- `confusion_matrix_best_model.png`
- `cross_validation_summary.csv`
- `cost_benefit_thresholds.csv`
- `cost_benefit_curve.png`
- `submission_fd002.csv`

## Repository Notes

The dataset files are ignored using `.gitignore` to avoid uploading large or restricted data files. To reproduce the project, place the FD002 files manually inside the `data/` folder.