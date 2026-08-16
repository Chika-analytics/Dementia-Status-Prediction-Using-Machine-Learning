# Dementia-Status-Prediction-Using-Machine-Learning

# Project Overview

Dementia is a major public health concern, particularly among the ageing population. Understanding the characteristics associated with different levels of dementia can help researchers identify patterns that may warrant earlier attention and further investigation.

This project uses machine learning classification techniques to analyse a real-world dementia dataset and predict an individual's Dementia Status across four categories:

- Normal
- Mild
- Moderate
- Severe

Rather than focusing only on model accuracy, this project also investigates which features contribute most to the model's predictions.

The central question explored in this project is:

«Which characteristics in the dataset are most useful for distinguishing dementia status, and what insights can be drawn from these patterns?»

This project was particularly interesting to me because of its connection to the elderly and the possibility of using data analysis to better understand factors associated with cognitive health later in life.

# Project Objectives

The main objectives of this project were to:

1. Explore and understand the dementia dataset.
2. Identify data-quality issues and prepare the dataset for machine learning.
3. Examine relationships between the available features.
4. Build models capable of classifying dementia status.
5. Compare the performance of different machine-learning algorithms.
6. Evaluate predictions using multiple classification metrics.
7. Identify the features that contributed most to the predictions.
8. Apply cross-validation to assess model consistency.
9. Perform hyperparameter tuning using GridSearchCV.
10. Draw meaningful insights from the data while distinguishing predictive association from causation.

# Dataset

The dataset contains patient-level information related to dementia status.

Target Variable

"Dementia_Status"

The target contains four categories representing different dementia-status levels:

- Normal
- Mild
- Moderate
- Severe

For machine-learning purposes, the categorical target was encoded into numerical classes.

Features Used

The analysis included variables relating to:

- Age
- Gender
- MMSE Score
- Education Years
- Physical Activity Hours
- Family History
- Hypertension
- Diabetes
- Other available patient characteristics

The "Karachi_District" column was removed before modelling because it was considered an unnecessary feature for the prediction task.

# Exploratory Data Analysis

The first stage of the project focused on understanding the structure and quality of the data.

Missing Values

The dataset was checked for missing values using:

df_dementia.isna().sum()

No missing-value problem requiring imputation was identified.

Dataset Structure

The dataset information was inspected using:

df_dementia.info()

This helped identify the data types and distinguish between numerical and categorical variables.

Target Distribution

The distribution of "Dementia_Status" was examined to understand the representation of each class.

The classes were not equally represented:

Dementia Status Class| Number of Records
Class 2| 200
Class 0| 150
Class 1| 100
Class 3| 50

This imbalance is important when interpreting model performance because overall accuracy may not fully represent how well a model performs on each individual class.

# Data Preprocessing

Several preprocessing steps were performed before model training.

1. Removing an Unnecessary Feature

"Karachi_District" was removed from the dataset:

df_dementia1 = df_dementia.drop(columns="Karachi_District")

2. Encoding Categorical Variables

Categorical variables were converted into numerical representations using pandas categorical encoding.

Variables encoded included:

- Gender
- Family History
- Hypertension
- Diabetes
- Dementia Status

3. Feature and Target Separation

The predictors were assigned to "X", while "Dementia_Status" was assigned to "y".

X = df_dementia1.iloc[:, :-1]
y = df_dementia1.iloc[:, -1]

4. Train-Test Split

The data was divided into training and testing sets using an 80/20 split:

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

This allowed the models to learn from the training data and then be evaluated on unseen test data.

5. Feature Scaling

Standardization was applied for Logistic Regression using "StandardScaler".

This was particularly important because Logistic Regression initially produced a convergence warning.

# Machine Learning Models

Three classification algorithms were implemented.

1. Logistic Regression

Logistic Regression was used as a linear baseline model.

It achieved:

- Accuracy: 85%
- Precision: 87%
- Recall: 85%
- F1-score: 84%
- ROC-AUC: 98.3%

The model demonstrated strong overall predictive ability but performed differently across the individual dementia-status classes.

2. Decision Tree

A Decision Tree was trained to identify classification patterns through a series of decision rules.

The initial model achieved:

- Accuracy: 100%
- Precision: 100%
- Recall: 100%
- F1-score: 100%
- ROC-AUC: 100%

Although this was the strongest result on the initial test set, a perfect score should be interpreted carefully, particularly with a relatively small dataset.

Rather than assuming that 100% accuracy automatically means the model is ready for real-world deployment, further validation would be required.

3. Random Forest

Random Forest was used as an ensemble model combining multiple decision trees.

It achieved:

- Accuracy: 96%
- Precision: 97%
- Recall: 96%
- F1-score: 96%
- ROC-AUC: 99.9%

Random Forest also provided an opportunity to investigate feature importance, which became one of the most important parts of the project.

# Model Comparison

Model| Accuracy| Precision| Recall| F1-Score| ROC-AUC
Logistic Regression| 85%| 87%| 85%| 84%| 98.3%
Decision Tree| 100%| 100%| 100%| 100%| 100%
Random Forest| 96%| 97%| 96%| 96%| 99.9%

The Decision Tree produced the highest test-set accuracy, followed by Random Forest and Logistic Regression.

However, model selection was not based solely on accuracy. Cross-validation and hyperparameter tuning were also performed to better understand model performance.

# Feature Importance

One of the most valuable parts of the project was examining which variables contributed most to the Random Forest's predictions.

The feature importance results were:

Feature| Importance
MMSE Score| 69.35%
Physical Activity Hours| 9.54%
Age| 9.25%
Education Years| 5.03%
Hypertension| 1.80%
Gender| 1.77%
Family History| 1.64%
Diabetes| 1.62%

# Key Finding

MMSE Score was overwhelmingly the most influential feature in the Random Forest model.

With approximately 69.35% of the model's feature importance, MMSE score contributed substantially more predictive information than any other variable included in the model.

This is understandable because MMSE is a measure of cognitive function. However, it is important not to interpret this result as evidence that MMSE causes dementia.

Instead, the finding means:

«Within this dataset and this particular model, MMSE score contained the most information for distinguishing between the dementia-status categories.»

- Physical Activity and Dementia Status

Physical activity was the second most influential feature, contributing approximately 9.54% of the Random Forest's feature importance.

This finding was particularly interesting because physical activity is potentially modifiable, unlike age.

However, the machine-learning model only demonstrates predictive importance/association. It does not prove that increasing physical activity will prevent dementia.

Further longitudinal and causal research would be necessary to establish that relationship.

- Age

Age contributed approximately 9.25% of the model's feature importance.

Age is not a modifiable factor, but its contribution demonstrates that demographic characteristics can contain useful predictive information when distinguishing dementia-status categories.

The finding also raises an important prevention-oriented question:

«If age cannot be changed, which potentially modifiable factors can be addressed earlier in life?»

- Education

Education Years contributed approximately 5.03% of the model's feature importance.

This finding raises interesting questions about the relationship between education, cognitive reserve and later-life cognitive health.

However, the model cannot establish that additional years of education prevent dementia. It only demonstrates that education years contributed predictive information within this dataset.

# Correlation Analysis: An Important Machine Learning Lesson

A correlation matrix was created to examine relationships between the variables.

One particularly interesting observation was that some variables showed weak linear correlation with the encoded dementia-status target, while still proving useful to the Random Forest model.

This demonstrates an important distinction:

«Correlation does not tell the whole story about predictive power.»

Correlation primarily measures linear association, whereas tree-based machine-learning models can identify:

- Nonlinear relationships
- Interactions between variables
- Complex decision patterns

Therefore, a feature having a weak correlation does not automatically mean that it has no predictive value.

# What Did the Models Predict?

The models were trained to classify individuals into one of four dementia-status categories:

Normal → Mild → Moderate → Severe

Given an individual's available characteristics, the models attempt to determine the dementia-status category that best matches the learned patterns in the training data.

For example:

Patient characteristics
        ↓
Machine Learning Model
        ↓
Dementia Status Prediction
        ↓
Normal / Mild / Moderate / Severe

The models therefore address a multiclass classification problem rather than a simple dementia/no-dementia problem.

# Cross-Validation

To assess whether the models' performance was consistent across different subsets of the data, 5-fold cross-validation was performed.

The mean cross-validation results were approximately:

Model| Mean Cross-Validation Score
Logistic Regression| 96.4%
Decision Tree| 100%
Random Forest| 97.6%

Cross-validation provided additional evidence about model performance beyond a single train-test split.

It also reinforced an important machine-learning principle:

«A single train-test accuracy score should not be the only basis for evaluating a model.»

# Hyperparameter Optimization

GridSearchCV was used to investigate whether different model configurations could improve model performance.

Logistic Regression

The parameter tested was:

C = [0.1, 1, 10]

The best parameter identified was:

C = 10

Decision Tree

The parameter tested was:

max_depth = [6, 10, 15]

The best configuration selected:

max_depth = 6

Random Forest

The parameters tested were:

n_estimators = [20, 50, 100]
max_depth = [6, 10, 15]

The best configuration was selected through GridSearchCV.

# A Key Lesson From Optimization

An important discovery from the optimization stage was that hyperparameter tuning did not simply make every test-set accuracy score higher.

This is an important machine-learning lesson.

Optimization is not about forcing a model to produce the highest possible score on one test set.

The objective is to identify configurations that provide better generalization and more reliable performance on unseen data.

# Key Insights From the Project

The most important insights from this analysis were:

1. MMSE was the dominant predictive feature

With approximately 69.35% feature importance, MMSE score was substantially more influential than the other variables in the Random Forest model.

2. Physical activity was the second strongest feature

Physical activity hours contributed approximately 9.54%, making it one of the more notable potentially modifiable variables in the dataset.

3. Age was also highly informative

Age contributed approximately 9.25%, reinforcing its importance in distinguishing dementia status.

4. Education showed meaningful predictive contribution

Education years accounted for approximately 5.03% of feature importance.

5. Feature importance is not the same as causation

The model identifies variables that were useful for prediction. It does not establish that those variables cause dementia.

6. Accuracy alone can be misleading

Because the dataset contains multiple classes with unequal representation, precision, recall, F1-score and confusion matrices are important for understanding model behaviour.

7. Machine learning can reveal patterns that simple correlation may not

The Random Forest identified predictive value in variables whose individual linear correlations with the target were weak.

8. A perfect score requires careful investigation

The Decision Tree achieved 100% test accuracy and 100% cross-validation performance. While impressive, such performance should be independently validated before considering real-world deployment.

# Why These Findings Matter

The motivation behind this project extends beyond predicting dementia status.

Dementia primarily affects older populations, and understanding patterns associated with cognitive decline could potentially contribute to earlier identification of areas that deserve attention.

The findings from this project suggest that variables related to cognitive performance, physical activity, age and education contained substantial predictive information within this dataset.

However, these findings should be treated as hypotheses and areas for further investigation, rather than clinical recommendations or proof of causation.

A stronger future study could use longitudinal data to investigate whether certain factors measured earlier in life are associated with the later development of dementia.

That distinction is important:

Prediction can identify patterns.

Longitudinal and causal research can help determine whether changing those factors actually changes outcomes.

# Technologies and Libraries

The project was developed using Python and Jupyter Notebook.

Programming Language

- Python

Data Analysis

- Pandas
- NumPy

Data Visualization

- Matplotlib
- Seaborn

Machine Learning

- Scikit-learn

Models

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Model Evaluation

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC
- Cross-Validation

Model Optimization

- GridSearchCV
- Hyperparameter tuning

# Project Structure

Dementia-Dataset-Machine-Learning/
│
├── Dementia Dataset (1).ipynb
├── dementia_karachi_dataset.csv
├── README.md
│
└── visualizations/
    ├── Correlation Heatmap
    ├── Decision Tree Confusion Matrix Heatmap
    ├── Random Forest Confusion Matrix Heatmap
    ├── Comparable Accuracy Scores
    ├── Default Accuracy Score
    ├── Optimized Accuracy Score
    └── Combined Optimized Default Accuracy Score

File names may vary depending on how the notebook outputs are saved.

# How to Run the Project

1. Clone the repository

git clone https://github.com/your-username/dementia-machine-learning.git

2. Navigate to the project directory

cd dementia-machine-learning

3. Install the required libraries

pip install pandas numpy matplotlib seaborn scikit-learn jupyter

4. Launch Jupyter Notebook

jupyter notebook

5. Open

Dementia Dataset (1).ipynb

6. Ensure the dataset is in the same directory

dementia_karachi_dataset.csv

Then run the notebook cells sequentially.

# Limitations

Despite the strong model performance, several limitations should be considered.

Dataset Size

The dataset contains a relatively limited number of observations for drawing broad conclusions about dementia.

Class Imbalance

The dementia-status categories are not equally represented, particularly the smallest class.

Observational Data

The analysis identifies patterns and predictive relationships but does not establish causation.

Feature Limitations

The model can only learn from variables included in the dataset. Important dementia-related factors that were not measured cannot be assessed.

External Validation

The models were evaluated using the available dataset. Independent external validation on another population would be necessary before considering clinical or real-world use.

Potential Overfitting

The 100% performance obtained by the Decision Tree warrants further investigation and validation before interpreting it as evidence of generalizable real-world performance.

# Future Improvements

Future work could improve the project by:

- Collecting or using a larger dataset.
- Obtaining longitudinal data that follows individuals over time.
- Investigating additional potential risk factors.
- Addressing class imbalance using appropriate techniques.
- Performing more extensive hyperparameter tuning.
- Comparing additional algorithms such as XGBoost, SVM and K-Nearest Neighbors.
- Applying explainable AI techniques such as SHAP.
- Performing external validation on an independent dataset.
- Investigating whether potentially modifiable variables remain predictive after controlling for confounding factors.
- Exploring causal inference methods to distinguish association from causation.
- Developing a clinically validated risk-prediction framework if appropriate data becomes available.

# Key Takeaway

This project reinforced an important lesson for me as I continue learning Data Science:

«Machine learning is not just about achieving a high accuracy score.»

It is about understanding the data, evaluating the model critically, interpreting the patterns responsibly, and asking better questions.

In this project, the model's predictions showed that MMSE score was by far the strongest predictive feature, while physical activity, age and education also contributed meaningful predictive information.

The most interesting part, however, was not simply knowing which model performed best.

It was learning to ask:

What is the model learning from the data?

Why is it learning that?

What does the finding actually mean?

And most importantly:

What can we investigate next?

That is the part of Data Science I found most valuable in this project.

# Author

Chika Eze

Data Science & AI Enthusiast | Pharmacy Graduate

This project is part of my ongoing journey of building practical Data Science projects and learning how machine learning can be applied to real-world problems.

⭐ If You Find This Project Useful

If you find the project, analysis or insights useful, feel free to ⭐ star the repository and explore the notebook.
