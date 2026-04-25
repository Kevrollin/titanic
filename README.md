# Assignment 2: Titanic Dataset – Data Cleaning, Feature Engineering & Selection

## Overview

This project builds a clean, richly-engineered feature set from the Kaggle Titanic dataset, preparing it for predictive survival modelling. The work is split into three clearly separated phases — cleaning, engineering, and selection — each documented in both a Jupyter Notebook and standalone Python scripts.

**Dataset:** [Titanic – Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/competitions/titanic)

---

## Project Structure

```
assignment2_titanic/
│
├── data/
│   ├── train.csv               ← Raw training data (download from Kaggle)
│   ├── test.csv                ← Optional: for final predictions
│   ├── train_cleaned.csv       ← Output of data_cleaning.py
│   ├── train_engineered.csv    ← Output of feature_engineering.py
│   └── train_features.csv      ← Final model-ready dataset
│
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb  ← Full walkthrough with visualisations
│
├── scripts/
│   ├── data_cleaning.py        ← Part 1: Clean raw data
│   ├── feature_engineering.py  ← Part 2: Engineer new features
│   └── feature_selection.py    ← Part 3: Select best features
│
├── README.md
└── requirements.txt
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/assignment2_titanic.git
cd assignment2_titanic
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download `train.csv` (and optionally `test.csv`) from [Kaggle](https://www.kaggle.com/competitions/titanic/data) and place them in the `data/` folder.

### 4a. Run the full pipeline via scripts

```bash
python scripts/data_cleaning.py && python scripts/feature_engineering.py && python scripts/feature_selection.py
```

Each script reads the previous step's output and saves its own. The scripts are self-contained and can be run independently if the input file exists.

### 4b. Explore via the notebook

```bash
jupyter notebook notebooks/Titanic_Feature_Engineering.ipynb
```

The notebook walks through all three parts interactively with explanations, code, and visualisations.

---

## Approach

### Part 1 – Data Cleaning

| Problem | Decision | Rationale |
|---------|----------|-----------|
| Age missing (~20%) | Median imputation by Pclass × Sex | Age varies by class and gender; group medians are more accurate than a global median |
| Embarked missing (2 rows) | Mode imputation | Only 2 values missing — dropping rows is wasteful |
| Cabin missing (~77%) | Extract Deck letter; label rest 'Unknown' | Too sparse to impute; the deck letter still carries signal |
| Fare outliers | Cap at 99th percentile | Prevents extreme values from distorting scaled and log-transformed features |

### Part 2 – Features Engineered

| Feature | Derived From | Rationale |
|---------|-------------|-----------|
| `FamilySize` | SibSp + Parch + 1 | Group size has a non-linear effect on survival |
| `IsAlone` | FamilySize == 1 | Solo travellers faced distinct challenges |
| `Title` | Name (regex) | Proxies for gender, age, and social status simultaneously |
| `Deck` | Cabin first letter | Physical proximity to lifeboats |
| `AgeGroup` | Age bins | Captures non-linear age-survival relationship |
| `FarePerPerson` | Fare / FamilySize | Better measure of individual wealth |
| `Fare_log` | log(Fare + 1) | Reduces right skew for linear/distance models |
| `Pclass_x_Sex_female` | Pclass × Sex_female | Joint class-gender interaction |
| `Age_x_Pclass` | Age × Pclass | Wealth-conditional age effect |

### Part 3 – Feature Selection

- Correlation analysis flags pairs with |r| > 0.90 as redundant
- A 300-tree Random Forest ranks all features by mean decrease in Gini impurity
- Features below 0.5% importance are dropped to prevent noise and overfitting

---

## Key Findings

1. **Title is the single strongest predictor** — it encodes gender, age, and social class in one variable. `Miss` and `Mrs` survive at far higher rates than `Mr`.
2. **FamilySize has a non-linear relationship** with survival — small families (2–4) survived best; very large families and solo travellers fared worse.
3. **Pclass and Fare are complementary** — first-class passengers paid more and survived more, but Fare per person after dividing by family size is a cleaner signal.
4. **Age and Deck add modest but real signal** after accounting for Title and Pclass.
5. **Home advantage analogy**: just as certain conditions in international football favour home teams, certain Titanic demographics (female, first class, young) faced dramatically different odds.

---

## Requirements

See `requirements.txt`. Core libraries:

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Base plotting |
| `seaborn` | Statistical visualisations |
| `scikit-learn` | Random Forest, StandardScaler |
| `jupyter` | Interactive notebook environment |
