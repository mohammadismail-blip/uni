# Ensemble Learning for Employee Attrition Prediction

**Student:** Muhammad Ismail  \  
**Roll number:** 24F-AI-012  \  
**Course:** Machine Learning – Complex Computing Problem (CLO 2)

## Project summary

This project predicts whether an employee is likely to leave an organisation. It uses the IBM HR Analytics Employee Attrition dataset, which contains 1,470 employee records and 35 columns. The analysis compares a Decision Tree, Naïve Bayes, SVM, Bagging, and AdaBoost.

The project also checks overfitting and tests how the models behave when some training labels are deliberately changed. Since only about 16% of the employees in the dataset left, accuracy is reported together with precision, recall, and F1-score.

## Data preparation

The constant columns `EmployeeCount`, `Over18`, and `StandardHours` are removed. `EmployeeNumber` is also removed because it is an identifier, not a description of an employee. Numeric values are filled with the median, capped at the 1st and 99th percentiles, and standardised. Categorical values are filled with the most common category and one-hot encoded. The 15 strongest transformed features are kept with an ANOVA F-test.

All preparation steps are inside a scikit-learn pipeline. This prevents information from the validation or test data being used while the training transformations are learned.

## Results from five-fold cross-validation

| Model | CV accuracy | CV precision | CV recall | CV F1 |
|---|---:|---:|---:|---:|
| Decision Tree (unpruned) | 0.794 | 0.346 | 0.316 | 0.326 |
| Decision Tree (pruned) | 0.765 | 0.372 | 0.574 | 0.439 |
| Naïve Bayes | 0.688 | 0.354 | 0.611 | 0.417 |
| SVM (RBF) | 0.778 | 0.382 | 0.595 | 0.463 |
| Bagging | 0.838 | 0.502 | 0.411 | 0.449 |
| AdaBoost | 0.857 | 0.671 | 0.247 | 0.351 |

AdaBoost has the highest cross-validation accuracy and precision. SVM has stronger recall among the individual models, so it identifies more employees who may leave but also creates more false positives.

## Hold-out test results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Decision Tree (unpruned) | 0.772 | 0.292 | 0.298 | 0.295 |
| Decision Tree (pruned) | 0.759 | 0.338 | 0.532 | 0.413 |
| Naïve Bayes | 0.755 | 0.338 | 0.553 | 0.419 |
| SVM (RBF) | 0.762 | 0.365 | 0.660 | 0.470 |
| Bagging | 0.813 | 0.409 | 0.383 | 0.396 |
| AdaBoost | 0.844 | 0.522 | 0.255 | 0.343 |

## Noise experiment

At 30% flipped training labels, test accuracy is approximately 0.607 for the unpruned tree, 0.690 for Bagging, and 0.810 for AdaBoost. The exact values are averaged over ten random draws in the notebook. The result shows that the effect of noisy labels depends on both the algorithm and its settings.

## Dataset source

The dataset is the public IBM HR Analytics Employee Attrition dataset. The CSV was obtained from the public repository below:

<https://github.com/shantanu1109/IBM-HR-Analytics-Employee-Attrition-and-Performance-Prediction>

## Files

| File | Description |
|---|---|
| `Employee_Attrition_Ensemble_Analysis.ipynb` | Complete notebook with code, charts, evaluation, and discussion |
| `Employee_Attrition_Report.docx` | Rewritten editable report |
| `employee_attrition.csv` | Employee attrition dataset |
| `README.md` | Project description and run instructions |

## How to run

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

Keep the notebook and `employee_attrition.csv` in the same folder. Open the notebook in Jupyter or VS Code and run the cells from top to bottom. The random seed is fixed at 42 for reproducibility.
