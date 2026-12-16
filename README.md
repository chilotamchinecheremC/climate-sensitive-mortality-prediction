# Climate-Sensitive Mortality Prediction

## Project Overview

This project applies data science and machine learning techniques to explore mortality records and predict whether a recorded death belongs to the climate-sensitive or non-climate-sensitive category.

The project uses demographic, geographical, date-related, and weather information to identify patterns in the dataset and build classification models.

The main goal is to understand which features are useful for predicting the supplied classification and compare different machine learning algorithms to identify the best-performing model.

**Important:** This project predicts the classification provided in the dataset. It does not independently establish that climate conditions caused a particular death.

---

## Project Objectives

The objectives of this project are to:

- Explore and understand the mortality dataset.
- Identify patterns and relationships between the available features and the target variable.
- Clean and prepare the data for machine learning.
- Create additional features that may improve model performance.
- Train and compare different classification algorithms.
- Apply hyperparameter tuning to improve model performance.
- Identify the features that contribute most to the model's predictions.
- Evaluate the strengths and limitations of the selected model.

---

## Dataset Description

The dataset was provided by the project instructor.

It contains two files:

| Dataset | Rows | Columns |
|---|---:|---:|
| Training dataset | 3,146 | 13 |
| Test dataset | 1,030 | 12 |

The training dataset contains the target variable, while the test dataset does not.

### Features in the Dataset

The dataset contains the following information:

| Feature | Description |
|---|---|
| `ID` | Unique record identifier |
| `zone` | Residential zone (Rural or Peri-urban) |
| `gender` | Gender of the individual |
| `deathdate` | Date of death |
| `age` | Age of the individual |
| `avg_temperature` | Average temperature |
| `max_temperature` | Maximum temperature |
| `min_temperature` | Minimum temperature |
| `precipitation` | Precipitation measurement |
| `latitude` | Geographical latitude |
| `longitude` | Geographical longitude |
| `location` | Location associated with the record |
| `is_climate_sensitive` | Target variable (training dataset only) |

### Target Variable

The target variable is `is_climate_sensitive`.

It contains two classes:

| Class | Meaning | Records | Percentage |
|---|---|---:|---:|
| 1 | Climate-sensitive | 2,047 | 65.1% |
| 0 | Non-climate-sensitive | 1,099 | 34.9% |

The target variable is moderately imbalanced, with more records belonging to Class 1 than Class 0.

The method used by the instructor to generate this classification was not available during the analysis. This is an important limitation when interpreting the model's results.

---

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was carried out to understand the distribution of the features and identify patterns that could be useful for prediction.

### Major Findings

**1. Age**

Age showed the strongest relationship with the target variable.

- Climate-sensitive records had a median age of approximately 1 year.
- Non-climate-sensitive records had a median age of approximately 46 years.
- A large number of climate-sensitive records were concentrated among individuals aged 0–5 years.

This suggests that age is an important feature for distinguishing between the two classes in this dataset.

**2. Gender**

The dataset contained approximately 52.3% males and 47.7% females.

The percentage of climate-sensitive records was:

- Female: 67.2%.
- Male: 63.2%.

The difference was relatively small, suggesting that gender had a weaker relationship with the target than age.

**3. Residential Zone**

The dataset contained:

- Rural records: 62.7%.
- Peri-urban records: 37.3%.

The climate-sensitive proportions were relatively similar:

- Rural: 65.7%.
- Peri-urban: 64.1%.

**4. Location**

The dataset contained 39 unique locations. Some differences in the target distribution were observed across locations, although smaller groups require careful interpretation.

**5. Temperature and Precipitation**

- Average temperatures were similar across the two target classes.
- The median average temperature was approximately 22°C.
- The median maximum temperature was approximately 26.2°C.
- Precipitation had a median of approximately 1 mm.
- Temperature and precipitation showed weak direct relationships with the target variable.

However, weak individual relationships do not automatically mean these features are useless for prediction.

**6. Date-Related Patterns**

The analysis showed that:

- Records were more concentrated around May and June.
- A smaller increase was observed around November and December.
- The proportion of climate-sensitive records varied slightly across months and weekdays.

These findings describe the available records and should not be interpreted as proof that particular months or days cause climate-sensitive deaths.

---

## Data Preprocessing and Feature Engineering

Several preprocessing and feature engineering steps were carried out before model training.

### 1. Data Preparation

Working copies of the original training and test datasets were created to preserve the original data.

The initial data inspection showed:

- No missing values.
- No duplicate records.
- No major data-quality issues identified during the initial checks.

### 2. Date Feature Extraction

The `deathdate` column was converted into a datetime format.

Two additional features were extracted:

- `day_of_week`
- `month_name`

These features were created to investigate possible weekly and seasonal patterns.

### 3. Temperature Range

A new feature called `temperature_range` was created:

`temperature_range = max_temperature - min_temperature`

This represents the difference between the maximum and minimum temperatures.

### 4. Log Transformation of Precipitation

A new feature called `log_precipitation` was created using:

`log_precipitation = log1p(precipitation)`

This transformation was applied to reduce the influence of very large precipitation values.

### 5. Feature Selection

The `ID` and original `deathdate` columns were excluded from the initial model features.

The final feature set contained:

- 9 numerical features.
- 5 categorical features.

**Numerical features:**

- `age`
- `avg_temperature`
- `max_temperature`
- `min_temperature`
- `precipitation`
- `latitude`
- `longitude`
- `temperature_range`
- `log_precipitation`

**Categorical features:**

- `zone`
- `gender`
- `location`
- `day_of_week`
- `month_name`

This gave a total of 14 input features before encoding.

### 6. Encoding and Scaling

The following preprocessing techniques were used:

- One-Hot Encoding was applied to categorical features to convert text categories into numerical representations.
- StandardScaler was applied to numerical features for Logistic Regression.
- Numerical features were passed through without scaling for Decision Tree and Random Forest models.

Scikit-learn pipelines and ColumnTransformer were used to combine preprocessing and model training.

---

## Model Development

Three machine learning classification algorithms were trained and evaluated.

### 1. Logistic Regression

Logistic Regression was used as a baseline classification model.

It provided a simple way to understand how well a linear classification algorithm could distinguish between the two classes.

### 2. Decision Tree Classifier

The Decision Tree model was used to identify patterns through a series of decision rules.

It was also useful for examining which features contributed to the model's predictions.

### 3. Random Forest Classifier

Random Forest combines multiple decision trees to make predictions.

It was included to compare the performance of an ensemble learning algorithm with that of a single Decision Tree.

### Train-Validation Split

The training dataset was divided into training and validation sets using an 80:20 split.

The following settings were used:

- Test size: 20%.
- Random state: 42.
- Stratification: Enabled.

Stratification helped maintain the original class distribution in both sets.

The instructor-provided test dataset was kept separate from the model development and validation process.

---

## Model Evaluation

The models were evaluated using multiple classification metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Measures the percentage of correct predictions |
| Precision | Measures how many positive predictions were correct |
| Recall | Measures how many actual positive records were identified |
| F1-score | Balances precision and recall |
| Macro F1 | Calculates the average F1-score across both classes equally |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |

Macro F1 was particularly useful because it gives equal importance to both classes, even when the dataset is imbalanced.

---

## Baseline Model Results

The initial models were trained before hyperparameter tuning.

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 73.33% | 74.13% | 71.27% |
| Precision | 74.80% | 78.00% | 74.41% |
| Recall | 89.02% | 83.90% | 85.12% |
| F1-score | 81.29% | 80.85% | 79.41% |
| ROC-AUC | 74.92% | 76.57% | 75.34% |

The baseline Decision Tree achieved the highest accuracy and ROC-AUC.

Logistic Regression achieved the highest recall, while Random Forest had the lowest accuracy among the three models.

---

## Cross-Validation

Stratified 5-fold cross-validation was used on the training split to assess model performance across different data partitions.

The results were:

| Model | Mean Accuracy | Mean Macro F1 | Mean ROC-AUC | Mean Balanced Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 72.89% | 68.14% | 74.18% | 67.42% |
| Decision Tree | 72.38% | 69.24% | 75.21% | 69.14% |
| Random Forest | 71.70% | 67.01% | 74.27% | 66.43% |

The Decision Tree achieved the highest mean Macro F1, ROC-AUC, and balanced accuracy during this baseline cross-validation comparison.

---

## Hyperparameter Tuning

Hyperparameter tuning was performed to find better model settings and improve performance.

### 1. Grid Search

GridSearchCV was applied to the three models.

It tested different combinations of hyperparameters using 5-fold stratified cross-validation.

Macro F1 was used as the main scoring metric because both classes were important to the project.

### 2. Tuned Decision Tree

The best Decision Tree parameters found through Grid Search were:

| Hyperparameter | Best Value |
|---|---|
| `max_depth` | 3 |
| `min_samples_split` | 10 |
| `min_samples_leaf` | 15 |

The model achieved a best cross-validation Macro F1 score of approximately 71.27%.

### 3. Tuned Logistic Regression

Grid Search was used to test different values of `C` and class weights.

The tuned model achieved:

- Accuracy: 74.92%.
- Macro F1: 72.11%.
- ROC-AUC: 75.64%.

### 4. Tuned Random Forest

Grid Search explored different combinations of:

- Number of trees.
- Maximum tree depth.
- Minimum samples required to split a node.
- Minimum samples required at a leaf.
- Maximum number of features considered at each split.

The tuned model achieved:

- Accuracy: 73.02%.
- Macro F1: 67.78%.
- ROC-AUC: 76.50%.

---

## Tuned Model Comparison

The following table presents the validation performance of the three tuned models.

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 74.92% | **75.56%** | 73.02% |
| Precision | **80.00%** | 79.09% | 75.32% |
| Recall | 81.95% | 84.88% | **87.07%** |
| F1-score | 80.96% | **81.88%** | 80.77% |
| Macro F1 | 72.11% | **72.16%** | 67.78% |
| ROC-AUC | 75.64% | **78.39%** | 76.50% |

The tuned Decision Tree achieved the strongest overall results across most of the evaluation metrics.

However, Logistic Regression performed almost equally well in Macro F1, while Random Forest achieved the highest recall.

---

## Randomized Search

RandomizedSearchCV was also applied to the Decision Tree to explore additional hyperparameter combinations.

The results were compared with those of the Grid Search Decision Tree.

| Metric | Grid Search | Randomized Search |
|---|---:|---:|
| Accuracy | **75.56%** | 73.49% |
| Precision | 79.09% | **80.92%** |
| Recall | **84.88%** | 77.56% |
| F1-score | **81.88%** | 79.20% |
| Macro F1 | **72.16%** | 71.33% |
| ROC-AUC | **78.39%** | 73.46% |

Randomized Search achieved slightly higher precision, but Grid Search performed better on the other five metrics.

Therefore, Randomized Search did not provide an overall improvement.

---

## Feature Importance

Feature importance was examined using the selected Grid Search Decision Tree.

The results showed:

| Feature | Importance |
|---|---:|
| Age | 94.10% |
| Gender (Female) | 3.71% |
| Minimum Temperature | 1.28% |
| Temperature Range | 0.91% |

Age was by far the most influential feature used by the fitted Decision Tree.

This agrees with the patterns observed during EDA, where age showed a strong relationship with the target variable.

However, feature importance does not establish causation. A zero importance score means the particular tree did not use that feature for its splits; it does not prove that the feature has no relationship with the target.

---

## Final Model Selection

The **Grid Search Decision Tree** was selected as the leading model based on the validation results.

Its performance was:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 75.56% |
| Precision | 79.09% |
| Recall | 84.88% |
| F1-score | 81.88% |
| Macro F1 | 72.16% |
| ROC-AUC | 78.39% |

The model was selected because it achieved the best overall balance across most of the evaluation metrics.

Its advantage over Logistic Regression in Macro F1 was very small, so the two models should be considered close competitors.

---

## Key Recommendations

Based on the findings, the following recommendations are suggested:

1. **Investigate the target variable:** Clarify how `is_climate_sensitive` was generated, especially whether age or other available features were used to assign the labels.
2. **Collect more climate information:** Future datasets should include additional environmental variables that may help explain climate-related patterns.
3. **Include population data:** Population denominators are needed to calculate and compare mortality rates across locations and groups.
4. **Expand the dataset:** More records across different locations and periods could improve the reliability of future analysis.
5. **Improve validation:** Use a fresh holdout or a more rigorous validation method to obtain a stronger estimate of performance on unseen data.

---

## Project Limitations

The project has some important limitations:

- The method used to generate the target variable is unknown.
- Age accounts for a very large proportion of the selected model's feature importance, raising a possible target leakage concern.
- The dataset contains only 3,146 training records.
- Population denominators are unavailable, so actual mortality rates cannot be calculated.
- The available weather features may not capture all environmental factors associated with mortality.
- The validation dataset was used repeatedly during model selection and tuning, so the reported validation scores should not be treated as independent final performance estimates.
- The model identifies patterns in the supplied classification; it does not prove that climate conditions caused the recorded deaths.

---

## Conclusion

This project demonstrated how data science and machine learning can be used to explore mortality records and predict a supplied climate-sensitive classification.

Through exploratory data analysis, age emerged as the strongest feature associated with the target variable. Other features, including gender, location, temperature, and precipitation, showed weaker direct relationships.

Three classification algorithms were trained and compared. After hyperparameter tuning, the Grid Search Decision Tree achieved the strongest overall validation performance.

The selected model recorded **75.56% accuracy, 72.16% Macro F1, and 78.39% ROC-AUC**.

Although these results are encouraging, further investigation is needed to understand how the target variable was generated and whether the model is learning information already contained in the target definition.

The project provided practical experience in data exploration, preprocessing, feature engineering, classification, cross-validation, hyperparameter tuning, and model evaluation.

---

## Tools and Technologies

The project was developed using:

- **Python** – Main programming language.
- **JupyterLab / Jupyter Notebook** – Data analysis and model development environment.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical operations.
- **Matplotlib** – Data visualisation.
- **Seaborn** – Exploratory data visualisation.
- **Scikit-learn** – Data preprocessing, machine learning, cross-validation, hyperparameter tuning, and model evaluation.

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/chilotamchinecheremC/climate-sensitive-mortality-prediction
```

### 2. Navigate to the Project Folder

```bash
cd climate-sensitive-mortality-prediction
```

### 3. Install the Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 4. Start Jupyter Notebook

```bash
jupyter notebook
```

Or open JupyterLab:

```bash
jupyter lab
```

### 5. Open the Project Notebook

Open the project notebook and run the cells in order.

**Note:** The dataset files must be placed in the locations specified in the notebook. The instructor-provided data may not be publicly available in this repository.

---

## Future Work

Possible future improvements include:

- Investigating the target-generation method.
- Testing the effect of removing potentially leaked features.
- Performing permutation feature importance analysis.
- Exploring additional machine learning algorithms.
- Applying more robust validation methods.
- Evaluating the selected model on the instructor-provided test dataset when the final prediction stage begins.
- Exploring ways to explain model predictions more clearly.

---

## Team Project

This project was completed as a group data science capstone project involving two members.

The work covered the main stages of a machine learning project, from understanding the dataset and exploring patterns to training, evaluating, and comparing predictive models.

**Project Title:** Climate-Sensitive Mortality Prediction  
**Project Type:** Machine Learning – Binary Classification  
**Target Variable:** `is_climate_sensitive`  
**Selected Model:** Tuned Decision Tree Classifier (Grid Search)
