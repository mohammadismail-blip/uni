# Multi-Model Ensemble for Noisy Data Classification

Machine Learning – Complex Computing Problem (CLO 2)

## Group Members

| Name | Roll No |
|---|---|
| Muhammad Qasim Khan | 24F-AI-015 |
| Muhammad Ismail | 24F-AI-012 |
| Talha Mazhar | 24F-AI-022 |
| Muslim Zain | 24F-AI-031 |

## About the Project

This project builds a machine learning pipeline on the **Titanic Survival** dataset (891 passengers) to predict whether a passenger survived. The data is noisy: it has missing values, outliers and irrelevant or redundant columns. We clean the data, train and compare three classifiers, improve them with ensemble learning, and study how each model behaves when we add extra label noise.

## What We Did

1. **Data preprocessing**
   - Removed the leaky column `alive` and the redundant columns `class`, `who`, `adult_male`, `embark_town`, `alone`, and `deck` (77% missing).
   - Filled missing `age` with the median and missing `embarked` with the most common value.
   - Capped extreme `fare` values (1st and 99th percentile), standardized numeric features and one-hot encoded categorical ones.
   - Added a `family_size` feature and kept the 7 best features with an ANOVA F-test.
   - All steps are in one scikit-learn `Pipeline`, so no information leaks from the validation or test data.
2. **Models:** Decision Tree, Naive Bayes and SVM (RBF), evaluated with 5-fold stratified cross-validation and tuned with `GridSearchCV`.
3. **Ensembles:** Bagging (decision trees) and AdaBoost.
4. **Evaluation:** accuracy, precision, recall and F1-score, plus confusion matrices for every model.
5. **Overfitting:** an unpruned tree vs. a pruned tree, with a depth-vs-accuracy plot.
6. **Noise experiment:** we flipped 5–30% of the training labels (averaged over 10 random draws) and tested on clean data.

## Results (hold-out test set, 20%)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree (unpruned) | 0.821 | 0.785 | 0.739 | 0.761 |
| Decision Tree (pruned) | 0.777 | 0.809 | 0.551 | 0.655 |
| Naive Bayes | 0.737 | 0.677 | 0.609 | 0.641 |
| SVM (RBF) | 0.810 | 0.830 | 0.638 | 0.721 |
| Bagging (Decision Trees) | 0.804 | 0.827 | 0.623 | 0.711 |
| AdaBoost | 0.777 | 0.723 | 0.681 | 0.701 |

The test set is small (179 passengers), so cross-validation is the more reliable comparison. In 5-fold cross-validation the pruned tree, SVM, Bagging and AdaBoost all reach about 0.81 accuracy.

## Key Findings

- The unpruned tree overfits: 0.97 training accuracy vs. 0.78 in validation. Pruning cut this gap to about 0.02.
- On clean data the ensembles are about as good as the tuned SVM and pruned tree.
- With 30% flipped labels, the unpruned tree drops from 0.821 to 0.635, while Bagging only drops from 0.804 to 0.732. Averaging many trees reduces the effect of noisy rows.
- AdaBoost lost little accuracy here (0.777 to 0.747) because we used shallow trees, but boosting is generally more sensitive to noisy labels.

## Files

| File | Description |
|---|---|
| `ML_Assignment_Ensemble_Noisy_Data.ipynb` | Jupyter Notebook with code, comments, plots and results |
| `ML_Assignment_Report.pdf` | Short report (2 pages) |
| `ML_Assignment_Report.docx` | Editable version of the report |
| `titanic.csv` | Dataset (Titanic, from the seaborn-data repository) |

## How to Run

1. Install Python 3 and the libraries:
   ```
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
2. Keep `titanic.csv` in the same folder as the notebook. If it is missing, the notebook downloads it from the internet.
3. Open `ML_Assignment_Ensemble_Noisy_Data.ipynb` in Jupyter or VS Code and choose **Run All**. The last section (noise experiment) takes a few minutes.

Random seeds are fixed (`42`), so the results can be reproduced.
