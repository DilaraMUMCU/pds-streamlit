# Recipe Reviews and User Feedback Classification

- **Author:** Dilara Mumcu
- **Course:** Programming for Data Science (Term Project)
- **Live Streamlit App:** `[ADD YOUR STREAMLIT APP LINK HERE AFTER DEPLOYMENT]`

---

## 1. Project Overview & Motivation

In today's crowded digital recipe platforms, users are overwhelmed by thousands of options where simple star ratings alone often fail to reflect true recipe quality—either due to inflated averages or unrated reviews (`0` stars). Choosing a poorly vetted recipe leads directly to wasted time, money, and food ingredients.

This interactive Streamlit application walks through a complete, leakage-free data science classification workflow to predict recipe review star ratings (`0`–`5`) from community engagement signals (`user_reputation`, `reply_count`, `thumbs_up`, `thumbs_down`, `best_score`) and review text (`text`). This data-driven approach directly supports **RecipEase**, a recipe application designed to help users discover trustworthy, high-quality recipes faster while minimizing kitchen waste.

---

## 2. Dataset Description & Source

- **Dataset Name:** Recipe Reviews and User Feedback Dataset
- **Source:** [UCI Machine Learning Repository (Dataset #911)](https://archive.ics.uci.edu/dataset/911/recipe+reviews+and+user+feedback+dataset)
- **Origin:** User reviews collected from the top 100 recipes on [Allrecipes.com](https://www.allrecipes.com)
- **Size:** `18,182` rows (reviews) × `14` columns
- **Target Variable:** `stars` (`0` to `5`, where `0` represents a review submitted without clicking a star rating)
- **Predictive Variables:**
  - Numeric engagement features: `user_reputation`, `reply_count`, `thumbs_up`, `thumbs_down`, `best_score`
  - Review text feature (used via TF-IDF inside the modeling pipeline): `text`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), per UCI Machine Learning Repository.

---

## 3. Application Structure (6 Tabs)

1. **Data Overview:** Dataset metadata, RecipEase problem relevance, data preview, shape, styled data types table, summary statistics (`describe()`), variable definitions, and target class distribution.
2. **Data Visualization:** Interactive **Scatter Plot**, **Histogram**, and **Box Plot** (with outlier toggle) accompanied by feature-specific explanations next to each chart.
3. **Data Pre-processing:** Leakage-free missing value detection & constant imputation (`text`: 2 missing values → `""`), predictor correlation analysis & heatmap, and scale check explaining why feature scaling is not required for Random Forest.
4. **Feature Importance & Selection:** Stratified `80/20` train/test split (`random_state=7`); **Random Forest Feature Importance** (embedded method) and **Correlation Coefficient Analysis** (filter method) computed strictly on the training set, with sorted tables, bar charts, comparison, and Feature Selection / PCA justification.
5. **Classification Model:** Leakage-free `scikit-learn` `Pipeline` (`ColumnTransformer`) combining unscaled numeric predictors and a training-fitted Bigram `TfidfVectorizer` with a `RandomForestClassifier` (`class_weight="balanced_subsample"`), 3-model test comparison table, confusion matrix, honest performance interpretation, and test Accuracy / Error Rate.
6. **Make a Prediction:** Interactive `st.form` interface allowing users to enter engagement metrics and a review text to obtain a predicted star rating, class probability chart, and visible model reliability metrics.

---

## 4. How to Run Locally

1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

---

## 5. Repository Contents

| File | Description |
| :--- | :--- |
| `app.py` | Main Streamlit web application (Tabs 1–6) |
| `requirements.txt` | Python dependencies required to run and deploy the app |
| `data/recipe_reviews_and_user_feedback.csv` | Recipe Reviews and User Feedback dataset (UCI #911) |
| `README.md` | Project documentation, references, and AI Use Statement |

---

## 6. References

- **Dataset:** Recipe Reviews and User Feedback. UCI Machine Learning Repository (Dataset #911). https://archive.ics.uci.edu/dataset/911/recipe+reviews+and+user+feedback+dataset
- **Course Materials:** Assoc. Prof. Elif Kartal, *Programming for Data Science* lecture notes (*Feature Selection Methods* and *Principal Component Analysis*), Istanbul University, Faculty of Economics, Department of Management Information Systems (MIS).
- **Documentation:**
  - Streamlit Documentation: https://docs.streamlit.io
  - scikit-learn Documentation: https://scikit-learn.org/stable/
  - pandas Documentation: https://pandas.pydata.org/docs/
  - Matplotlib & Seaborn Documentation: https://matplotlib.org/ | https://seaborn.pydata.org/

---

## 7. AI Use Statement

During this project, **Google Gemini (Antigravity)** was used strictly as an interactive learning and coding assistant under my active supervision and critical review.

- **My Role & Ownership:**
  - I selected the dataset, framed the problem around my own recipe application (**RecipEase**), and directed all analytical and design decisions across the app.
  - I treated AI strictly as a tool, reasoning through and evaluating every single step myself before accepting anything. Whenever the AI made mistakes along the way, I identified them and corrected them through my own interventions.
- **Parts Where AI Assisted:**
  - Explaining data science concepts (skewness, class imbalance, data leakage, embedded vs. filter feature selection, and `scikit-learn` `Pipeline` mechanics) and discussing how they relate to course slides.
  - Assisting with drafting, refactoring, and debugging Streamlit and `scikit-learn` code (such as `ColumnTransformer`, `TfidfVectorizer`, and `class_weight="balanced_subsample"` inside the `Pipeline`).
- **How Outputs Were Checked:**
  - Every statistic, chart, feature importance ranking, confusion matrix, and live prediction was verified directly against `recipe_reviews_and_user_feedback.csv`, cross-checked with the course slides and project guidelines, and tested locally via `streamlit run app.py` before deployment.
