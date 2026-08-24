# 🏏 IPL Match Win Prediction

A machine learning project that predicts the winning probability of an IPL team during a live match using match conditions such as batting team, bowling team, city, current score, overs completed, and wickets lost.

The project follows a complete machine learning workflow:

**Data Collection → Data Cleaning → Feature Engineering → Exploratory Analysis → Train/Test Split → Encoding → Model Training → Model Evaluation → Model Comparison → Logistic Regression Selection → Probability Prediction → Streamlit Deployment**

---

## 📌 Project Overview

The objective of this project is to build a machine learning model that predicts the probability of winning for the batting team during an IPL match.

Instead of simply predicting:

> "Team A will win"

the final application provides a probability-based prediction such as:

```text
Batting Team  : 72%
Bowling Team  : 28%
```

This makes the application more useful because it shows the model's estimated confidence for both teams.

---

# 🎯 Problem Statement

During an IPL match, the probability of winning changes continuously depending on the current match situation.

The goal of this project is to build a machine learning system that can estimate the winning probability using the current state of the match.

The model considers factors such as:

* Batting team
* Bowling team
* City
* Current score
* Overs completed
* Wickets lost
* Runs required
* Balls remaining
* Current run rate
* Required run rate

The final model is integrated into a **Streamlit web application** where users can enter the current match situation and receive the predicted winning probabilities.

---

# ⚙️ Feature Engineering

Feature engineering was one of the most important parts of this project.

For every point during an innings, the following features were calculated.

### Current Score

The total number of runs scored by the batting team so far.

```text
current_score
```

### Runs Required

The number of runs still required to win the match.

```text
runs_left = target - current_score
```

### Balls Remaining

The number of deliveries remaining in the innings.

```text
balls_left = 120 - balls_bowled
```

### Wickets Remaining

The number of wickets still available to the batting team.

```text
wickets_left = 10 - wickets_lost
```

### Current Run Rate

The current scoring rate.

```text
current_run_rate =
current_score / overs_completed
```

### Required Run Rate

The scoring rate required to chase the target.

```text
required_run_rate =
runs_left / overs_remaining
```

---

# 🧠 Target Variable

The target variable represents whether the batting team eventually won the match.

The target was converted into a binary classification problem.

```text
1 → Batting team wins
0 → Batting team loses
```

Therefore, the machine learning models solve a **binary classification problem**.

---

# 🔀 Train/Test Split

The data was divided into training and testing datasets.

A chronological split was used rather than randomly shuffling the match situations.

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)
```

# 🔤 Categorical Feature Encoding

Machine learning models cannot directly work with categorical values such as:

```text
Mumbai Indians
Chennai Super Kings
Mumbai
Delhi
Kolkata
```

Therefore, categorical variables were converted into numerical representations using **One-Hot Encoding**.

The categorical features included:

```text
batting_team
bowling_team
city
```

The numerical features were passed through without encoding.

---

# 🧩 OneHotEncoder

The encoder was configured with:

```python
OneHotEncoder(
    handle_unknown='ignore'
)
```

## Why `handle_unknown='ignore'`?

Suppose the model was trained without seeing a particular category.

Later, the Streamlit application receives that category as input.

Without:

```python
handle_unknown='ignore'
```

the encoder could produce an error.

With:

```python
handle_unknown='ignore'
```

the encoder safely handles previously unseen categories.

This makes the prediction application more robust.

---

# 🔗 Pipeline

The preprocessing and model were combined using a Scikit-learn `Pipeline`.

Conceptually:

```text
Raw Input
    ↓
ColumnTransformer
    ↓
One-Hot Encoding
    ↓
Numerical Features
    ↓
Machine Learning Model
    ↓
Prediction
```

The pipeline ensures that exactly the same preprocessing used during training is also used during prediction.

This is particularly important when deploying the model in Streamlit.

---

# 🤖 Machine Learning Models Tested

Several classification algorithms were evaluated before selecting the final model.

The models tested were:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost

The purpose was not to immediately choose Logistic Regression.

Instead, multiple algorithms were trained and evaluated using the same dataset and preprocessing approach.

---

# 1️⃣ Logistic Regression

Logistic Regression was used as one of the main classification models.

Although the name contains "Regression", Logistic Regression is primarily used for **classification problems**.

It estimates the probability that an observation belongs to a particular class.

For this project:

```text
Class 0 → Batting team loses
Class 1 → Batting team wins
```

The model can therefore provide probabilities such as:

```text
Win probability = 0.73
Loss probability = 0.27
```

This probability output is particularly useful for a live match prediction application.

---

# 2️⃣ Decision Tree

Decision Tree is a rule-based model that repeatedly splits the data based on feature values.

For example, the model may learn relationships similar to:

```text
If wickets_left is high
AND
required_run_rate is low
→ higher probability of winning
```

Decision Trees are easy to interpret but can overfit the training data.

---

# 3️⃣ Random Forest

Random Forest combines multiple Decision Trees.

Instead of relying on a single tree, it builds an ensemble of trees and combines their predictions.

Random Forest was also evaluated as part of the model comparison.

The important point is that the model was evaluated on the same chronological test set rather than selecting it simply because of its performance on the training data.

---

# 4️⃣ Gradient Boosting

Gradient Boosting builds models sequentially.

Each new model attempts to improve the errors made by the previous models.

It is a powerful algorithm for tabular classification problems and was therefore included in the comparison.

---

# 5️⃣ XGBoost

XGBoost is another gradient-boosting algorithm designed for high-performance machine learning.

It was also tested to determine whether a more advanced boosting model could outperform the simpler approaches.

---

# 📈 Model Evaluation

The models were evaluated using multiple classification metrics.

The following metrics were calculated:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

Using multiple metrics is important because accuracy alone does not provide a complete picture of model performance.

---

# 📐 Evaluation Metrics

## Accuracy

Accuracy measures the percentage of total predictions that were correct.

```text
Accuracy =
Correct Predictions / Total Predictions
```

---

## Precision

Precision measures how many of the observations predicted as wins were actually wins.

```text
Precision =
True Positives / (True Positives + False Positives)
```

---

## Recall

Recall measures how many of the actual wins were correctly identified by the model.

```text
Recall =
True Positives / (True Positives + False Negatives)
```

---

## F1 Score

F1-score combines precision and recall.

```text
F1 =
2 × Precision × Recall /
(Precision + Recall)
```

It is useful when we want a balance between precision and recall.

---

# 📊 Model Comparison Results

The models were evaluated on the chronological test dataset.

| Model                   |   Accuracy |  Precision |     Recall |   F1 Score |
| ----------------------- | ---------: | ---------: | ---------: | ---------: |
| **Logistic Regression** | **72.96%** | **76.82%** | **74.01%** | **75.39%** |
| Decision Tree           |     69.93% |    72.996% |     73.43% |     73.21% |
| Random Forest           |     68.72% |     76.34% |     63.89% |     69.56% |
| Gradient Boosting       |     71.63% |     78.02% |     68.64% |     73.03% |
| XGBoost                 |     65.43% |     71.93% |     62.66% |          — |

> The values above are from the final chronological evaluation performed in the project.

---

# 🏆 Why Logistic Regression Was Selected

The final model selected for the application was **Logistic Regression**.

The decision was not based only on one metric.

Logistic Regression achieved:

```text
Accuracy  = 72.96%
Precision = 76.82%
Recall    = 74.01%
F1 Score  = 75.39%
```

It provided the best overall balance among the tested models on the final chronological test set.

In particular, Logistic Regression achieved the highest F1-score among the models evaluated in this final comparison.

More importantly, Logistic Regression is well suited to this application because the project requires **probability estimates**, not just a class label.

---

# 🔍 Why Accuracy Alone Was Not Used

Choosing a model only because it has the highest accuracy can be misleading.

For example, a model could have relatively high precision but poor recall.

That means the model may correctly identify some wins but miss a significant number of actual winning situations.

Therefore, the project considered:

```text
Accuracy
Precision
Recall
F1-score
```

together.

This provided a more complete evaluation of the models.

---

# 📊 Logistic Regression Confusion Matrix

The final Logistic Regression confusion matrix was:

```text
[[4502, 1783],
 [2075, 5909]]
```

This can be interpreted as:

```text
True Negatives  = 4502
False Positives = 1783
False Negatives = 2075
True Positives  = 5909
```

The confusion matrix helped evaluate how the model performed for both winning and losing situations.

---

# 🧠 Final Logistic Regression Pipeline

The final model was implemented together with preprocessing using a pipeline.

The general structure was:

```python
preprocessor = ColumnTransformer(
    transformers=[
        (
            'cat',
            OneHotEncoder(handle_unknown='ignore'),
            ['batting_team', 'bowling_team', 'city']
        )
    ],
    remainder='passthrough'
)
```

The Logistic Regression model was then combined with this preprocessing:

```python
pipe = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('model', LogisticRegression())
    ]
)
```

The pipeline was trained using:

```python
pipe.fit(X_train, y_train)
```

---

# 🔮 How Logistic Regression Produces the Prediction

The most important part of the final application is the use of:

```python
predict_proba()
```

Instead of only returning:

```python
0
```

or:

```python
1
```

the model returns probabilities for both classes.

For example:

```python
result = pipe.predict_proba(input_data)
```

The result can look conceptually like:

```text
[[0.28, 0.72]]
```

The two values represent:

```text
0.28 → probability of losing
0.72 → probability of winning
```

Therefore:

```python
loss = result[0][0]
win = result[0][1]
```

The application converts these probabilities into percentages.

For example:

```python
st.header(
    batting_team + " - " + str(round(win * 100)) + "%"
)

st.header(
    bowling_team + " - " + str(round(loss * 100)) + "%"
)
```

If:

```text
win  = 0.72
loss = 0.28
```

the Streamlit application displays:

```text
Batting Team - 72%
Bowling Team - 28%
```

---

# 🖥️ Streamlit Application

The trained Logistic Regression pipeline is integrated into a Streamlit application.

The user provides the current match situation, including information such as:

* Batting team
* Bowling team
* City
* Target score
* Current score
* Overs completed
* Wickets lost

The application calculates the required derived features and passes them to the trained pipeline.

The model then returns the winning and losing probabilities.

---



# 📋 Final Model Selection

After comparing the tested algorithms:

```text
Decision Tree
Random Forest
Gradient Boosting
XGBoost
Logistic Regression
```

the final model selected was:

# Logistic Regression

The main reasons were:

* Strong overall performance
* Highest F1-score among the evaluated models
* Good precision
* Good recall
* Probability-based output
* Simple and efficient
* Easy to integrate with Streamlit
* Works effectively with the engineered numerical and categorical features
* Pipeline allows consistent preprocessing

---

# 💾 Model Saving

The final trained pipeline can be saved using Python's `pickle` module.

For example:

```python
import pickle

pickle.dump(pipe, open('pipe.pkl', 'wb'))
```

The saved file contains the trained preprocessing and Logistic Regression model.

It can later be loaded in the Streamlit application.

```python
pipe = pickle.load(open('pipe.pkl', 'rb'))
```

This means the application does not need to retrain the model every time it starts.

---

# 🌐 Deployment

The project is designed to be used as an interactive Streamlit web application.

The application allows users to enter a match situation and immediately receive the predicted winning probability.

---

# 🛠️ Technologies Used

### Programming Language

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* XGBoost

### Visualization

* Matplotlib
* Seaborn

### Web Application

* Streamlit

### Model Serialization

* Pickle

---

# 📦 Project Structure

```text
IPL-Match-Prediction/
│
├── data/
│   ├── matches.csv
│   └── deliveries.csv
│
├── notebooks/
│   └── IPL_Match_Prediction.ipynb
│
├── app.py
│
├── pipe.pkl
│
├── requirements.txt
│
└── README.md
```

The exact file names may vary depending on the final repository structure.

---

# ▶️ How to Run the Project Locally

## 1. Clone the repository

```bash
git clone <your-repository-url>
```

## 2. Open the project

```bash
cd IPL-Match-Prediction
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Run Streamlit

```bash
streamlit run app.py
```

The application will open in the browser.

---

# 📈 Key Learning Outcomes

Through this project, I worked with the complete machine learning lifecycle:

### Data Handling

* Reading IPL datasets
* Cleaning data
* Handling inconsistent team names
* Filtering relevant teams
* Combining multiple datasets

### Feature Engineering

* Calculating runs left
* Calculating balls left
* Calculating wickets left
* Calculating current run rate
* Calculating required run rate

### Machine Learning

* Binary classification
* Logistic Regression
* Decision Tree
* Random Forest
* Gradient Boosting
* XGBoost

### Model Evaluation

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### Preprocessing

* One-Hot Encoding
* ColumnTransformer
* Pipeline
* Handling unknown categories

### Deployment

* Model serialization
* Streamlit
* Probability-based predictions

---

# ⚠️ Important Considerations

The prediction is a **machine learning estimate**, not a guaranteed result.

IPL matches contain many unpredictable factors such as:

* Player performance
* Pitch conditions
* Weather
* Pressure situations
* Injuries
* Tactical decisions
* Individual player form

Therefore, the predicted probability should be interpreted as the model's estimated likelihood based on the available features.

---

# 🚀 Future Improvements

Possible improvements include:

* Adding player-level features
* Including player form
* Including venue statistics
* Including toss information
* Including batting and bowling strength
* Hyperparameter tuning
* Cross-validation designed specifically for time-dependent data
* Testing additional ensemble models
* Adding live score integration
* Updating predictions ball-by-ball
* Improving the Streamlit UI
* Deploying the application publicly

---

# 🏁 Conclusion

This project demonstrates an end-to-end machine learning solution for IPL match win prediction.

Multiple classification algorithms were trained and evaluated rather than selecting a model without comparison.

The evaluated models included:

```text
Logistic Regression
Decision Tree
Random Forest
Gradient Boosting
XGBoost
```

Each model was evaluated using:

```text
Accuracy
Precision
Recall
F1-score
Confusion Matrix
```

After comparing their performance on the chronological test data, **Logistic Regression** was selected as the final model because it provided the strongest overall balance of precision, recall, and F1-score while also naturally supporting probability-based predictions.

The final Logistic Regression pipeline combines:

```text
Feature Engineering
        ↓
One-Hot Encoding
        ↓
ColumnTransformer
        ↓
Logistic Regression
        ↓
predict_proba()
        ↓
Winning Probability
```

The trained pipeline is then integrated into a Streamlit application to provide an interactive IPL match win-probability prediction system.

---

# 👨‍💻 Author

**Anish**

Machine Learning / Data Science Project

---

## ⭐ Project Highlights

* 🏏 IPL Match Win Prediction
* 📊 End-to-end Machine Learning Pipeline
* 🧹 Data Cleaning & Feature Engineering
* 🔤 One-Hot Encoding
* 🔗 Scikit-learn Pipeline
* 🤖 Multiple ML Model Comparison
* 📈 Accuracy, Precision, Recall & F1 Evaluation
* 🧮 Confusion Matrix Analysis
* 🎯 Logistic Regression Final Model
* 📊 Probability-based Prediction
* 🖥️ Streamlit Application
* 💾 Pickle Model Deployment
