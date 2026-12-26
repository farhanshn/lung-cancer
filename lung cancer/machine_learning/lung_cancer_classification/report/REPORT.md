# Lung Cancer Classification: Project Report

## 1. Goal
Practise a full machine learning workflow by predicting `LUNG_CANCER` (YES/NO) from survey answers. This is a learning project, not a diagnostic tool.

## 2. Data
- File: `data/raw/survey_lung_cancer.csv`
- 309 rows, 16 columns: gender, age, 13 habits and symptoms, and the target
- No missing values, 33 duplicate rows
- Target: 270 YES, 39 NO (very imbalanced)

## 3. Exploration
- Age ranges from 21 to 87 (median 62).
- About 90% of men and 85% of women in the data are YES.
- The largest differences between YES and NO are in allergy, alcohol consumption, swallowing difficulty, wheezing and coughing.
- The strongest correlation is between anxiety and yellow fingers (about 0.57).

## 4. Preprocessing
- Removed duplicates, leaving 276 rows.
- Encoded gender and target as 0/1, and recoded symptoms from 1/2 to 0/1.
- Saved the clean data to `data/processed/lung_cancer_clean.csv`.
- Split 80/20 into training and test sets, stratified by target.
- Scaled age inside the model pipeline to avoid data leakage.

## 5. Modelling
5-fold cross-validation on the training set, with balanced class weights:

| Model | Accuracy | Balanced accuracy | ROC-AUC |
|---|---|---|---|
| Baseline (always YES) | 0.864 | 0.500 | 0.500 |
| Logistic regression | 0.841 | 0.810 | 0.930 |
| Random forest | 0.859 | 0.750 | 0.902 |
| SVM | 0.859 | 0.778 | 0.894 |

Logistic regression was chosen for its higher balanced accuracy and ROC-AUC.

## 6. Test results
On 56 unseen rows (48 YES, 8 NO):
- Balanced accuracy: 0.927
- ROC-AUC: 0.958
- All 8 NO cases and about 85% of YES cases were identified.

## 7. Limitations
The dataset is small and its collection method is unclear. With only 8 NO cases in the test set, the scores are unstable and do not apply to real patients.

## 8. Possible next steps
Tune the model settings, repeat cross-validation several times, and check the model on a larger, well documented dataset.
