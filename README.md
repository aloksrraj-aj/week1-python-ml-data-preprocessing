# Week 1: Python for Machine Learning & Data Preprocessing

## Project overview
This beginner project demonstrates loading a small student-performance CSV file, inspecting it, cleaning missing values, selecting useful features, encoding categories, scaling numeric columns, and performing basic exploratory data analysis (EDA).

The CSV is an **illustrative sample dataset created for this exercise**, not real student records.

## Files
- `student_performance.csv` — raw sample data with a few intentionally missing values.
- `preprocess.py` — complete Python preprocessing workflow.
- `requirements.txt` — Python packages required.
- `report.docx` — written internship report.

## Run the project
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `python preprocess.py`

The script creates:
- `cleaned_student_performance.csv`
- `preprocessed_features.csv`
- `average_score_by_stream.png`

## Methods demonstrated
1. Data loading with Pandas.
2. Inspection with `head()`, `info()`, `describe()`, and missing-value counts.
3. Duplicate checking and removal.
4. Median imputation for numeric columns.
5. Mode imputation for categorical columns.
6. Feature selection by removing student identifiers and names.
7. One-hot encoding with `pandas.get_dummies()`.
8. Min-max normalization with `MinMaxScaler`.
9. Grouped summary analysis and a bar chart.

## Notes
The dataset is deliberately small so a beginner can understand every step. In a real machine-learning project, preprocessing choices should be based on the dataset, target variable, train/test split, and evaluation design. Fit scalers and other learned transformations on training data only to avoid data leakage.
