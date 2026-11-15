# Machine Learning Projects

This repository documents my practical exploration of machine learning, with a particular focus on **model generalization, robustness, and statistical learning**.

As part of my studies in Data Science and Artificial Intelligence at École Polytechnique, I aim to brid# Machine Learning Projects

This repository documents my practical exploration of machine learning, with a particular focus on **model generalization, statistical learning, and empirical model evaluation**.

As part of my studies in Data Science and Artificial Intelligence at École Polytechnique, I aim to bridge theoretical concepts with practical experimentation, developing a deeper understanding of how machine learning algorithms behave, how their hyperparameters influence performance, and how well they generalize to unseen data.

## Forest Cover Type Classification

**Status: Completed**

### Overview

This project investigates the classification of seven forest cover types using cartographic and environmental features from the Kaggle *Forest Cover Type Prediction* dataset.

Beyond maximizing predictive accuracy, the objective is to understand how model complexity, hyperparameter optimization, and feature engineering influence out-of-sample performance.

The project follows a complete machine learning workflow, from exploratory data analysis and baseline modeling to advanced ensemble methods, error analysis, and final evaluation.

### Methodology

**1. Exploratory Data Analysis**

- Examined dataset structure, feature distributions, and class balance.
- Investigated relationships between topographic characteristics and forest cover types.
- Identified potentially informative features and overlapping distributions between classes.

**2. Baseline Models**

Implemented and evaluated three classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest

Analyzed their training and validation performances to understand model complexity, overfitting, and the bias-variance tradeoff.

**3. Hyperparameter Optimization**

Applied GridSearchCV and Optuna to optimize model performance.

Investigated the influence of key hyperparameters, including tree depth, number of estimators, and feature subsampling.

Compared manual hyperparameter exploration with automated optimization using different sampling strategies.

**4. Gradient Boosting Models**

Extended the analysis to more advanced ensemble methods:

- HistGradientBoostingClassifier
- XGBoost

Studied the relationship between learning rate, boosting iterations, model complexity, and generalization.

**5. Error Analysis and Feature Engineering**

Analyzed confusion matrices and class-specific prediction errors.

Identified Cover Types 1 and 2 as the most frequently confused classes and investigated their overlapping topographic feature distributions.

Developed a targeted feature engineering hypothesis combining elevation and terrain orientation:

\[
\text{Elevation\_Northness}
=
\text{Elevation}\times\cos(\text{Aspect})
\]

Evaluated whether this additional representation could improve classification performance, particularly for Cover Types 1 and 2.

### Key Results

| Model | Accuracy | Evaluation |
|---|---:|---|
| Logistic Regression (baseline) | ~70.3% | Validation |
| Decision Tree (baseline) | ~76.9% | Validation |
| Random Forest (baseline) | ~85.3% | Validation |
| HistGradientBoosting (optimized) | ~86.2% | 5-fold CV |
| HistGradientBoosting + engineered feature | ~86.4% | 5-fold CV |
| HistGradientBoosting (original) | **87.30%** | Held-out test |
| HistGradientBoosting + engineered feature | 85.45% | Held-out test |

*Results are reported with their respective evaluation protocols and should not all be interpreted as directly comparable.*

### Key Findings

**Model complexity and generalization**

Increasing model complexity improves training accuracy but does not necessarily translate into better performance on unseen observations. Hyperparameter optimization requires balancing model flexibility against overfitting.

**Understanding classification errors**

Cover Types 1 and 2 are frequently confused, partly reflecting similarities in their topographic characteristics. In particular, misclassified observations often exhibit elevation values characteristic of the class they are incorrectly assigned to.

**Feature engineering does not guarantee better generalization**

Adding `Elevation_Northness` slightly increased cross-validation accuracy from 86.20% to 86.43% and reduced the number of misclassifications between Cover Types 1 and 2 from 629 to 613.

However, the improvement did not generalize to the held-out test set, where accuracy decreased from 87.30% to 85.45%.

This illustrates an important lesson: **an improvement observed during model development does not necessarily translate into better out-of-sample performance.**

### Project Notebooks

| Notebook | Description |
|---|---|
| [01 — Exploratory Data Analysis](notebooks/01_exploratory_analysis.ipynb) | Dataset exploration and feature distributions |
| [02 — Baseline Models](notebooks/02_baseline_models.ipynb) | Logistic Regression, Decision Tree, and Random Forest |
| [03 — Hyperparameter Tuning](notebooks/03_paramtuning.ipynb) | GridSearchCV and Optuna optimization |
| [04 — Boosting Models](notebooks/04_boosting_models.ipynb) | HistGradientBoosting and XGBoost |
| [05 — Model Evaluation](notebooks/05_model_evaluation.ipynb) | Error analysis, feature engineering, and final evaluation |

### Tools and Technologies

Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost, Optuna, Joblib, and Jupyter Notebook.

### Dataset

Kaggle — [Forest Cover Type Prediction](https://www.kaggle.com/c/forest-cover-type-prediction/data)

The dataset contains cartographic and environmental features, including elevation, slope, terrain aspect, soil type, wilderness area, and distances to hydrological features, roadways, and fire points.

Raw CSV files are not included in the repository. They can be downloaded from Kaggle and placed in the project's `data/` directory.

---

### Final Takeaway

This project reinforced the importance of **rigorous validation and hypothesis-driven experimentation** in machine learning.

Rather than treating predictive accuracy as the sole objective, the analysis emphasizes understanding model behavior, identifying sources of classification error, and distinguishing genuine improvements in generalization from gains that may be specific to the development data.ge theoretical concepts with empirical experimentation, developing a deeper understanding of how machine learning algorithms behave and generalize to unseen data.

## Current Project: Forest Cover Type Classification

**Status:** In progress — Baseline Models

### Next step

-Creating evaluation.py to compute fastly accuracies with evaluate_model() and plot model performance according to hyperparameters with plot_validation_curve()

-Only stick to baseline models in 02, parameters tuning should be for a third section.

-Section 04: model comparison (F1-score, confusion matrices, error analysis)

-Section 05: robustness analysis

### Overview

This project investigates the classification of forest cover types using cartographic and environmental features, based on the Kaggle *Forest Cover Type Prediction* dataset.

Beyond achieving high predictive accuracy, the objective is to understand **how model complexity, feature selection, and data characteristics affect out-of-sample performance**.

### Research Questions

- How does model complexity influence overfitting and generalization?
- How do different classification algorithms compare on unseen observations?
- Which features contribute most to predictive performance?
- How robust are models to changes in the input data distribution?
- How does the amount of training data affect generalization?

### Methodology

The project is organized into successive stages:

1. **Exploratory Data Analysis:** Examine feature distributions, class balance, correlations, and potentially informative predictors.
2. **Data Preprocessing:** Investigate appropriate feature transformations and preprocessing strategies while avoiding data leakage.
3. **Baseline Model Comparison:** Compare interpretable baseline classifiers with more flexible models, including decision trees and Random Forests.
4. **Generalization Analysis:** Investigate model complexity, overfitting, learning curves, and out-of-sample performance.
5. **Robustness Experiments:** Evaluate model sensitivity to input perturbations and potential distribution shifts.

### Current Progress

The initial exploratory analysis examines:

- Dataset structure and feature types.
- Distribution of the seven forest cover classes.
- Pairwise correlations and potential multicollinearity.
- Relationships between environmental features and forest cover types.

**[View the Exploratory Data Analysis Notebook](notebooks/01_exploratory_analysis.ipynb)**

### Tools

Python, pandas, NumPy, seaborn, scikit-learn, and Jupyter Notebook.

### Dataset

Kaggle — [Forest Cover Type Prediction](https://www.kaggle.com/c/forest-cover-type-prediction/data)

The dataset contains cartographic features such as elevation, slope, soil type, wilderness area, and distances to hydrological features.

The raw CSV files are not included in this repository. They can be downloaded from Kaggle and placed in the project's `data/` directory.

---

*This repository is a work in progress. Additional experiments, models, and findings will be added as the project develops.*

