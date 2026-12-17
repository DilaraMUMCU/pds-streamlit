# -*- coding: utf-8 -*-
"""
@author: Dilara MUMCU
@title: Recipe Reviews and User Feedback Classification
@dataset: Recipe Reviews and User Feedback https://archive.ics.uci.edu/dataset/911/recipe+reviews+and+user+feedback+dataset
"""

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title="Recipe Reviews and User Feedback Classifier",
    layout="wide",
)


@st.cache_data
def load_data():
    return pd.read_csv("data/recipe_reviews_and_user_feedback.csv", index_col=0)


recipe = load_data()

FEATURE_COLS = [
    "user_reputation",
    "reply_count",
    "thumbs_up",
    "thumbs_down",
    "best_score",
]
TARGET_COL = "stars"


@st.cache_data
def get_train_test_data(df):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)


@st.cache_resource
def train_rf_model(X_train, y_train, n_estimators=100, max_depth=5):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=7,
    )
    model.fit(X_train, y_train)
    return model


@st.cache_data
def get_train_test_data_with_text(df):
    X = df[FEATURE_COLS + ["text"]]
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)


@st.cache_resource
def train_rf_tfidf_unweighted(X_train, y_train):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", FEATURE_COLS),
            ("text", TfidfVectorizer(max_features=500, stop_words="english"), "text"),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    min_samples_leaf=2,
                    random_state=7,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


@st.cache_resource
def train_rf_tfidf_pipeline(
    X_train,
    y_train,
    max_features=1500,
    n_estimators=150,
    min_samples_leaf=2,
):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", FEATURE_COLS),
            (
                "text",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                ),
                "text",
            ),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    class_weight="balanced_subsample",
                    min_samples_leaf=min_samples_leaf,
                    random_state=7,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


st.title("Recipe Reviews and User Feedback Classification")
st.markdown("Predicting recipe star ratings from user engagement metrics and review patterns.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance & Selection",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)



with tab1:
    #Data Overview
    st.subheader("Dataset and Problem Description")

    st.markdown(
        """
        - **Dataset Name:** Recipe Reviews and User Feedback
        - **Source:** [UCI Machine Learning Repository (Dataset #911)](https://archive.ics.uci.edu/dataset/911/recipe+reviews+and+user+feedback+dataset)
        - **Each row** represents one user review posted on one of the top 100 recipes on **Allrecipes.com**.
        -  **Why This Problem Matters Today?**  
          In today's crowded digital recipe platforms, users are overwhelmed by thousands of options where simple star ratings alone often fail to reflect true recipe quality—either due to inflated averages or unrated reviews (`0` stars). Choosing a poorly vetted recipe leads directly to wasted time, money, and food ingredients.  
          Analyzing user engagement signals alongside ratings—such as helpfulness votes (`thumbs_up`), community discussions (`reply_count`), and ranking scores (`best_score`)—allows us to separate genuinely reliable recipes from superficial ratings. This data-driven approach directly powers **RecipEase**, my recipe application designed to help users discover trustworthy, high-quality recipes faster while minimizing kitchen waste.
        """
    )

    st.divider()
    
    st.subheader("Data Preview and Summary")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (Reviews)", f"{recipe.shape[0]:,}")
    c2.metric("Columns (Attributes)", recipe.shape[1])
    c3.metric("Unique Recipes", recipe["recipe_code"].nunique())
    c4.metric("Missing Cells", int(recipe.isnull().sum().sum()))

    st.markdown("")

    st.write("**First 5 Rows:**")
    st.dataframe(recipe.head(5), use_container_width=True)
    
    st.markdown("")

    st.write("**Data Types:**")
    cols = list(recipe.columns)
    types = [str(t) for t in recipe.dtypes]
    mid = len(cols) // 2

    dtype_df = pd.DataFrame({
        "Column": cols[:mid],
        "Data Type ": types[:mid],
        "Column ": cols[mid:],
        "Data Type": types[mid:]
    })
    
    styled_dtype_df = dtype_df.style.set_properties(
    subset=dtype_df.columns[[0, 2]],
    **{"background-color": "#f7f8fa", "font-weight": "500"}
    )

    st.dataframe(styled_dtype_df, use_container_width=True, hide_index=True)
    
    st.markdown("")

    st.write("**Summary Statistics (Numeric Columns):**")
    st.dataframe(recipe.describe().round(2), use_container_width=True)

    st.divider()
    
    st.subheader("Target and Predictive Variables")
    
    st.markdown(
        """
        - **Target Variable (`stars`):** Star rating assigned by the reviewer (`0` to `5`).  
          *Note: `0` indicates that the user left a comment without selecting a star rating, while `1`–`5` are explicit ratings.*
        - **Predictive Variables (5 numeric review & user engagement features):**
          - `thumbs_up`: Number of upvotes (helpful votes) on the review.
          - `thumbs_down`: Number of downvotes on the review.
          - `reply_count`: Number of replies received by the review.
          - `best_score`: Platform-calculated helpfulness/ranking score of the comment.
          - `user_reputation`: Reputation score of the reviewer on the platform.
        - **Excluded Identifiers / Rank / Raw Fields:** `recipe_number` (an ordinal popularity rank of the recipe from 1–100 rather than a review-level measurement), `recipe_code`, `recipe_name`, `comment_id`, `user_id`, `user_name` and `created_at` are excluded from the numeric predictors. Review 'text' is used via TF-IDF in the classification model.
        """
    )
    
    st.markdown("")
    
    st.write("**Class Distribution of Target (`stars`):**")
    col_bar, col_dist = st.columns([2, 1])
    with col_bar:
        star_counts = recipe[TARGET_COL].value_counts().sort_index()
        star_pct = (star_counts / len(recipe) * 100).round(2)
        dist_df = pd.DataFrame(
            {"Stars": star_counts.index, "Count": star_counts.values, "Percentage (%)": star_pct.values}
        )
        st.bar_chart(star_counts)
    with col_dist:
        st.dataframe(dist_df, use_container_width=True, hide_index=True)
        st.caption(
            "Over 76% of all reviews have 5 stars, showing a strong class imbalance toward high ratings."
        )



with tab2:
    #Data Visualization

    st.subheader("Scatter Plot")
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        x_col = st.selectbox("Select X-axis feature:", FEATURE_COLS, index=2, key="scatter_x")
    with sc_col2:
        y_col = st.selectbox("Select Y-axis feature:", FEATURE_COLS, index=4, key="scatter_y")

    plot_col1, text_col1 = st.columns([2, 1])
    with plot_col1:
        fig1, ax1 = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(
            data=recipe,
            x=x_col,
            y=y_col,
            hue=TARGET_COL,
            palette="viridis",
            alpha=0.6,
            ax=ax1,
        )
        ax1.set_title(f"{x_col} vs. {y_col} Colored by Star Rating")
        ax1.set_xlabel(x_col)
        ax1.set_ylabel(y_col)
        ax1.legend(title="Stars", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with text_col1:
        st.markdown("#### Explanation")
        if x_col == y_col:
            st.write(
                f"You selected **`{x_col}`** on both axes, so every point lies on a straight diagonal line (`r = 1.00`). "
                "Choose two different features above to inspect how they interact across star ratings."
            )
        else:
            corr_val = recipe[x_col].corr(recipe[y_col])
            pair_key = frozenset([x_col, y_col])
            PAIR_INSIGHTS = {
                frozenset(["thumbs_up", "best_score"]): (
                    "As `thumbs_up` increases, `best_score` rises steeply along a curved trend, "
                    "confirming that community upvotes strongly drive Allrecipes' ranking algorithm. "
                    "The data splits into two distinct distributions, reflecting secondary ranking weights such as "
                    "review length (`text`) and downvotes (`thumbs_down`). Also, because `5-star` and `0-star` reviews "
                    "overlap heavily across the entire plot, additional features are required to classify star ratings accurately."
                ),
                frozenset(["thumbs_up", "thumbs_down"]): (
                    "Most reviews cluster near the origin with very few votes, while a smaller subset attracts high community "
                    "engagement. High `thumbs_up` values are dominated by `5-star` reviews, whereas reviews with "
                    "high `thumbs_down` values consist mostly of low-rated (`1-star` and `2-star`) or unrated (`0-star`) "
                    "comments. This clear directional split makes vote ratios a strong signal for distinguishing positive "
                    "and critical feedback."
                ),
                frozenset(["thumbs_down", "reply_count"]): (
                    "Since `reply_count` only takes integer values from `0` to `3`, the points lie along four distinct "
                    "lines rather than a continuous spread. Most reviews have zero replies with few downvotes and are "
                    "mainly `5-star`, whereas reviews with one or more replies and higher `thumbs_down` counts are "
                    "mostly low-rated (`1-star` and `2-star`) or unrated (`0-star`). This shows that critical or "
                    "controversial reviews are more likely to spark follow-up replies."
                ),
                frozenset(["thumbs_down", "best_score"]): (
                    "Most reviews cluster at low `thumbs_down` counts while spanning the full range of `best_score` "
                    "values, showing that having few downvotes alone does not guarantee a high ranking score. "
                    "However, as `thumbs_down` increases, reviews rarely reach the highest `best_score` levels and "
                    "consist predominantly of low-rated (`1-star` and `2-star`) or unrated (`0-star`) comments, "
                    "confirming that heavy community disapproval limits a review's visibility."
                ),##
                frozenset(["thumbs_up", "reply_count"]): (
                    "Since `reply_count` only takes integer values from `0` to `3`, the points lie along four distinct "
                    "lines rather than a continuous spread. Reviews with zero or one reply reach the highest `thumbs_up` "
                    "counts and are dominated by `5-star` ratings, while unrated (`0-star`) comments also appear frequently "
                    "among replied reviews—showing that helpful tips or questions often attract both upvotes and community "
                    "responses."
                ),
                frozenset(["best_score", "reply_count"]): (
                    "Since `reply_count` only takes integer values from `0` to `3`, the points lie along four distinct "
                    "lines rather than a continuous spread. Reviews with zero replies span the full `best_score` range "
                    "and are heavily dominated by `5-star` ratings, whereas reviews with one or more replies show a much "
                    "higher share of unrated (`0-star`) and lower-rated comments—with `5-star` reviews appearing mainly at "
                    "the highest `best_score` levels. Overall, reply count has only a weak direct relationship with a "
                    "review's ranking score."
                ),
                frozenset(["user_reputation", "best_score"]): (
                    "Most reviews come from users with `user_reputation` values clustered near zero while spanning "
                    "the full range of `best_score` values, showing that user reputation has little direct effect on a "
                    "review's ranking score. Among the fewer observations with higher `user_reputation`, points are "
                    "mostly `5-star` and `4-star`, though `best_score` still varies widely across this group."
                ),
                frozenset(["user_reputation", "thumbs_up"]): (
                    "There is no strong correlation between `user_reputation` and `thumbs_up`. Reviews with the highest "
                    "`thumbs_up` counts belong almost exclusively to users with near-zero `user_reputation`, while "
                    "observations with high `user_reputation` have low `thumbs_up` counts. Among high-upvote reviews, "
                    "`5-star` ratings dominate, with only a few unrated (`0-star`) comments."
                ),
                frozenset(["user_reputation", "thumbs_down"]): (
                    "There is no strong correlation between `user_reputation` and `thumbs_down`. The highest "
                    "`thumbs_down` counts occur almost exclusively among users with near-zero `user_reputation`, while "
                    "observations with high `user_reputation` remain at low `thumbs_down` levels. High-downvote reviews "
                    "consist predominantly of low-rated (`1-star` and `2-star`) or unrated (`0-star`) comments, whereas "
                    "high-reputation observations are mostly `5-star` and `4-star` ratings."
                ),
                frozenset(["user_reputation", "reply_count"]): (
                    "Since `reply_count` only takes integer values from `0` to `3`, the points lie along four distinct "
                    "lines rather than a continuous spread. There is no strong correlation between the two variables: "
                    "reviews from users with high `user_reputation` cluster almost entirely at zero replies, while "
                    "reviews with two or three replies appear mostly near zero `user_reputation`. High-reputation points "
                    "are `5-star` and `4-star` ratings, whereas observations at three replies are mostly unrated (`0-star`) comments."
                ),
            }
            st.write(
                f"This scatter plot compares **`{x_col}`** against **`{y_col}`** (`r = {corr_val:.2f}`), "
                "with each point colored by the review's **`stars`** rating (`0` to `5`)."
            )
            st.write(PAIR_INSIGHTS[pair_key])

    st.divider()

    selected_col = st.selectbox(
        "Select a numeric feature for the Histogram and Box Plot below:",
        FEATURE_COLS,
        index=4,
        key="dist_col",
    )

    st.subheader("Histogram")
    plot_col2, text_col2 = st.columns([2, 1])
    with plot_col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.histplot(data=recipe, x=selected_col, bins=30, kde=False, color="#4C72B0", ax=ax2)
        ax2.set_title(f"Distribution of {selected_col}")
        ax2.set_xlabel(selected_col)
        ax2.set_ylabel("Number of Reviews")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    with text_col2:
        mean_val = recipe[selected_col].mean()
        median_val = recipe[selected_col].median()
        skew_val = recipe[selected_col].skew()

        HIST_INSIGHTS = {
            "best_score": (
                "The distribution of `best_score` is heavily right-skewed, with vast majority of reviews concentrated "
                "in a single peak near `100`—representing the baseline score for reviews with minimal interaction. "
                "A smaller secondary peak appears around `200`, followed by a long, thin tail extending past `900`, "
                "while very few observations fall near `0`."
            ),
            "thumbs_up": (
                "The distribution of `thumbs_up` is heavily right-skewed, with the vast majority of reviews "
                "concentrated near zero. Beyond the first bin, frequencies drop sharply into a "
                "long, thin tail extending past `100`, showing that only a small fraction of reviews receive high "
                "numbers of upvotes."
                ),
            "thumbs_down": (
                "The distribution of `thumbs_down` is heavily right-skewed, with the vast majority of reviews "
                "(over 17,500) concentrated near zero. Beyond the first bin, frequencies drop sharply into a "
                "long, thin tail extending past `120`, indicating that high downvote counts are very rare."
            ),
            "reply_count": (
                "Since `reply_count` only takes discrete integer values from `0` to `3`, the distribution is "
                "concentrated at four distinct points rather than forming a continuous curve. Almost all reviews "
                "sit at `0`, while only a few hundred receive `1` reply and counts at `2` "
                "or `3` are negligible, indicating near-zero variance."
            ),
            "user_reputation": (
                "The distribution of `user_reputation` is heavily right-skewed, with the vast majority of reviews "
                "concentrated in the lowest bin near the baseline score. Frequencies drop sharply "
                "after the first two bins and form a long, thin tail extending past `500`, showing that high "
                "reputation scores occur in only a very small fraction of observations."
            ),
        }

        st.markdown("#### Explanation")
        st.write(
            f"This histogram shows the distribution of **`{selected_col}`** across all {len(recipe):,} reviews "
            f"(Mean = `{mean_val:.2f}`, Median = `{median_val:.2f}`, Skewness = `{skew_val:.2f}`)."
        )
        st.write(HIST_INSIGHTS[selected_col])
        st.write(
            "For classification, this heavy concentration near a single baseline means most reviews look very similar "
            "on this feature alone, so multiple features must be combined to separate star ratings."
        )

    st.divider()

    st.subheader("Box Plot")
    show_outliers = st.checkbox("Show outliers in Box Plot", value=True)

    plot_col3, text_col3 = st.columns([2, 1])
    with plot_col3:
        fig3, ax3 = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(
            data=recipe,
            x=TARGET_COL,
            y=selected_col,
            hue=TARGET_COL,
            legend=False,
            showfliers=show_outliers,
            palette="Set2",
            ax=ax3,
        )
        ax3.set_title(f"{selected_col} Distribution by Star Rating")
        ax3.set_xlabel("Star Rating (stars)")
        ax3.set_ylabel(selected_col)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with text_col3:
        means = recipe.groupby(TARGET_COL)[selected_col].mean()
        #q75s = recipe.groupby(TARGET_COL)[selected_col].quantile(0.75)

        BOX_INSIGHTS = {
            "best_score": (
                "Across all star ratings (`0`–`5`), the median and first quartile (`Q1`) sit at the baseline value "
                "of `100`, meaning at least half of the reviews in every category receive the floor score. With "
                "outliers hidden, `3`-star reviews display the widest interquartile range, followed by `0`- and `2`-star reviews, whereas `4`- and `5`-star "
                "categories collapse into flat lines because at least 75% of their observations equal `100`. When "
                "outliers are displayed, numerous upper outliers extend past `900`—most densely in `0`, `4`, and "
                "`5` stars—alongside a few low outliers near `0`."
            ),
            "thumbs_down": (
                "With outliers hidden, `1`-star reviews show the widest spread of downvotes whereas `2`- and `3`-star reviews drop to a median of `0` with "
                "narrower interquartile ranges. In contrast, `0`-, `4`-, and `5`-star "
                "categories collapse into flat lines at `0`, indicating that at least 75% of reviews in those groups "
                "receive no downvotes. When outliers are shown, extreme values extend above `120` in the `1`- and "
                "`0`-star categories, while high downvote counts are noticeably sparser among `4`- and `5`-star reviews."
            ),
            "thumbs_up": (
                "Across all star ratings (`0`–`5`), the median remains at `0`, indicating that at least half of the "
                "reviews in every category receive no upvotes. With outliers hidden, `1`-, `2`-, and `3`-star "
                "reviews exhibit an identical interquartile spread, "
                "whereas `0`-, `4`-, and `5`-star categories collapse into flat lines at `0` because at least 75% "
                "of their reviews receive zero upvotes. When outliers are shown, the highest extreme upvote counts "
                "appear in the `5`-star (exceeding `100`), `0`-star (up to `80`), and `4`-star (near `60`) categories."
            ),
            "reply_count": (
                "With outliers hidden, every star rating (`0`–`5`) collapses into a flat line at `0` because the "
                "first quartile, median, and third quartile all equal `0`. When outliers are displayed, isolated "
                "points appear at `1` and `2` across all ratings—and at `3` in the `0`-, `2`-, and `5`-star "
                "categories—confirming near-zero variance and no meaningful separation across star ratings."
            ),
            "user_reputation": (
                "With outliers hidden, every star rating (`0`–`5`) collapses into a flat line at the baseline score "
                "of `1.00`, as the first quartile, median, and third quartile all equal `1`. When outliers are "
                "displayed, upper outliers appear across all categories—reaching around `100` in `0`–`3` stars, "
                "`220` in `4` stars, and exceeding `500` in `5` stars—alongside a few isolated lower outliers at `0`."
            ),
        }

        st.markdown("#### Explanation")
        st.write(
            f"This box plot compares **`{selected_col}`** across star ratings (`0` to `5`). "
            f"Highest group mean: **`{means.idxmax()}` stars** (`{means.max():.2f}`); "
            f"lowest group mean: **`{means.idxmin()}` stars** (`{means.min():.2f}`)."
        )
        st.write(BOX_INSIGHTS[selected_col])



with tab3:
    #Data Pre-processing

    st.subheader("Missing Value Detection & Imputation")
    st.write("Before modeling, every column is checked for missing values. Missing entries can cause errors in machine learning algorithms or introduce bias if handled improperly.")

    missing_before = recipe.isnull().sum()
    missing_before_df = pd.DataFrame(
        {
            "Column": missing_before[missing_before > 0].index,
            "Missing Before": missing_before[missing_before > 0].values,
            "Missing (%)": (missing_before[missing_before > 0].values / len(recipe) * 100).round(3),
        }
    )
    
    recipe_clean = recipe.copy()
    recipe_clean["text"] = recipe_clean["text"].fillna("")

    missing_after = recipe_clean.isnull().sum()
    missing_after_df = pd.DataFrame(
        {
            "Column": missing_before[missing_before > 0].index,
            "Missing After": missing_after[missing_before[missing_before > 0].index].values,
        }
    )
    
    col1, col2, col3 = st.columns([1.1, 1.0, 1.6])

    with col1:
        st.markdown("**Before Imputation:**")
        st.dataframe(missing_before_df, use_container_width=True, hide_index=True)
        st.caption(f"Total missing values across all columns: {int(missing_before.sum())}")

    with col2:
        st.markdown("**After Imputation:**")
        st.dataframe(missing_after_df, use_container_width=True, hide_index=True)
        st.caption(f"Total missing values after imputation: {int(missing_after.sum())}")

    with col3:
        st.markdown("**Why & Method:**")
        st.markdown(
            """
            - All **5 numeric predictive variables** and the `stars` target have **0 missing values**.
            - Only the `text` column has **2 missing (`NaN`) values (`0.011%`)**, which is negligible and does not distort the overall distribution.
            - Without assuming whether these entries were left blank intentionally by users or caused by a system omission, we fill only those **2 missing entries** with a fixed empty string (`""`), preserving all valid numeric features without introducing artificial text or data leakage.
            """
        )

    st.divider()

    st.subheader("Correlation Analysis & Heatmap")
    st.write("Correlation analysis measures linear relationships between numeric variables to identify strongly related or redundant predictors.")

    corr_matrix = recipe_clean[FEATURE_COLS].corr()

    hm_col1, hm_col2 = st.columns([1.8, 1.2])
    with hm_col1:
        fig_hm, ax_hm = plt.subplots(figsize=(7.5, 5.5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            ax=ax_hm,
        )
        ax_hm.set_title("Correlation Heatmap of Numeric Predictive Variables")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    with hm_col2:
        r_up_best = corr_matrix.loc["thumbs_up", "best_score"]
        r_up_down = corr_matrix.loc["thumbs_up", "thumbs_down"]
        r_rep_down = corr_matrix.loc["reply_count", "thumbs_down"]
        st.markdown("**Interpretation:**")
        st.write(
            f"- **Strongest Predictor Pair (`thumbs_up` & `best_score`, `r = {r_up_best:.2f}`):** "
            "Reviews that receive more upvotes naturally get higher platform `best_score` values. "
            "Although strongly correlated, the value is well below `0.90`, so `best_score` still captures additional ranking factors and neither feature is strictly redundant."
        )
        st.write(
            f"- **Moderate Engagement Pairs:** `thumbs_up` & `thumbs_down` (`r = {r_up_down:.2f}`) and `reply_count` & `thumbs_down` (`r = {r_rep_down:.2f}`) "
            "tend to rise together on popular or controversial comments."
        )
        st.write(
            "- **Weakly Related Pairs:** `user_reputation` shows very weak linear correlation (`r = 0.01` to `0.14`) with all engagement metrics. "
            "This shows that among the predictors, no pair is nearly identical, so none of the 5 numeric features need to be dropped as redundant."
        )

    st.divider()

    st.subheader("Scale Check")
    st.write("Since numeric variables can vary widely in magnitude, reviewing the ranges of the 5 predictors helps assess whether normalization or standardization is required.")

    scale_summary = recipe_clean[FEATURE_COLS].agg(["min", "max", "mean", "std"]).T
    scale_summary["range"] = scale_summary["max"] - scale_summary["min"]
    scale_summary = scale_summary[["min", "max", "range", "mean", "std"]].round(2)

    sc_table, sc_decision = st.columns([1.3, 1.2])
    with sc_table:
        st.write("**Value Ranges of Numeric Predictors:**")
        st.dataframe(scale_summary, use_container_width=True)

    with sc_decision:
        st.success(
            "**Why Feature Scaling Is Not Required**  \n"
            "The numeric predictors span very different ranges (`reply_count`: `0–3`, `thumbs_up`: `0–106`, "
            "`thumbs_down`: `0–126`, `user_reputation`: `0–520`, `best_score`: `0–946`).  \n\n"
            "As observed in the Data Overview and Visualizations, these features are **heavily right-skewed and contain many outliers**. "
            "For this reason, **Random Forest** is used for classification—a tree-based algorithm that handles skewness and outliers naturally "
            "and splits on feature thresholds rather than distances. Because Random Forest is **insensitive to feature scales**, "
            "normalization or standardization is **not required**."
        )
        
    st.divider()
        
    st.info(
        "**Data Leakage Note:** Every step above is leakage-free. Missing value imputation uses a fixed constant (`\"\"`), "
        "the correlation heatmap inspects only relationships among the 5 numeric predictors (excluding the target `stars`), "
        "and the scale check examines feature ranges without fitting any data-dependent transformer on the full dataset. "
        "All target-related feature importance and modeling steps will be fitted **only on the training set**."
    )



with tab4:
    # Feature Importance & Selection
    
    st.write(
        "To evaluate which predictive variables contribute most to classifying star ratings without causing **data leakage**, "
        "the dataset is split into an **80% training set** (`14,545` reviews) and a **20% test set** (`3,637` reviews) "
        "before computing any target-based importance scores or correlations. Given the large dataset size, an 80/20 split allocates sufficient data "
        "for model learning while reserving a large unseen sample for reliable evaluation. Furthermore, "
        "**stratified sampling** is applied to preserve the original class distribution, "
        "ensuring that the imbalanced star-rating proportions remain consistent across both sets. All scores below are computed "
        "**strictly on the training set**."
    )


    X_train, X_test, y_train, y_test = get_train_test_data(recipe_clean)
    rf_fi = train_rf_model(X_train, y_train, n_estimators=100, max_depth=5)

    #Random Forest
    rf_imp_df = (
        pd.DataFrame(
            {
                "Feature": FEATURE_COLS,
                "Importance": rf_fi.feature_importances_,
                "Importance (%)": rf_fi.feature_importances_ * 100,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    rf_imp_df["Rank"] = rf_imp_df.index + 1
    rf_imp_df = rf_imp_df[["Rank", "Feature", "Importance", "Importance (%)"]]

    #Correlation
    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    correlation_matrix = train_df.corr()
    corr_with_target = correlation_matrix[TARGET_COL].drop(TARGET_COL)
    corr_df = (
        pd.DataFrame(
            {
                "Feature": corr_with_target.index,
                "Correlation": corr_with_target.values,
                "Absolute Correlation": corr_with_target.abs().values,
            }
        )
        .sort_values("Absolute Correlation", ascending=False)
        .reset_index(drop=True)
    )
    corr_df["Rank"] = corr_df.index + 1
    corr_df = corr_df[["Rank", "Feature", "Correlation", "Absolute Correlation"]]

    st.markdown(
        "**Why These Two Techniques?**  \n"
        "Because all 5 predictors are numeric, an embedded method (Random Forest) and a filter method (Correlation Coefficient Analysis) are applied to evaluate feature relevance from two different angles:\n"
        "- **Random Forest:** Captures **non-linear** threshold relationships and shows how much each feature contributes to predicting star ratings.\n"
        "- **Correlation Coefficient Analysis:** Measures **linear** relationship strength and reveals the **direction** (positive or negative) of each predictor's impact on star ratings, which tree-based importance scores alone do not show."
    )


    st.divider()

    st.subheader("Random Forest")
    rf_tcol, rf_pcol = st.columns([1.1, 1.4])
    with rf_tcol:
        st.write("**Importance Table:**")
        st.dataframe(
            rf_imp_df.style.format({"Importance": "{:.4f}", "Importance (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )

    with rf_pcol:
        fig_rf, ax_rf = plt.subplots(figsize=(6.5, 3.8))
        plot_rf = rf_imp_df.sort_values("Importance", ascending=True)
        ax_rf.barh(plot_rf["Feature"], plot_rf["Importance"], color="#2E86AB")
        ax_rf.set_title("Random Forest with Target 'stars'")
        ax_rf.set_xlabel("Importance Score")
        ax_rf.set_ylabel("Feature")
        for i, val in enumerate(plot_rf["Importance"]):
            ax_rf.text(val + 0.008, i, f"{val:.3f}", va="center", fontsize=9)
        ax_rf.set_xlim(0, plot_rf["Importance"].max() * 1.18)
        plt.tight_layout()
        st.pyplot(fig_rf)
        plt.close(fig_rf)

    st.divider()

    st.subheader("Correlation Coefficient Analysis")
    cr_tcol, cr_pcol = st.columns([1.1, 1.4])
    with cr_tcol:
        st.write("**Correlation Table:**")
        st.dataframe(
            corr_df.style.format({"Correlation": "{:+.4f}", "Absolute Correlation": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

    with cr_pcol:
        fig_cr, ax_cr = plt.subplots(figsize=(6.5, 3.8))
        plot_cr = corr_df.sort_values("Absolute Correlation", ascending=True)
        bar_colors = ["#D9534F" if v < 0 else "#4C72B0" for v in plot_cr["Correlation"]]
        ax_cr.barh(plot_cr["Feature"], plot_cr["Correlation"], color=bar_colors)
        ax_cr.axvline(0, color="black", linewidth=0.8)
        ax_cr.set_title("Pearson Correlation with Target 'stars'")
        ax_cr.set_xlabel("Correlation (r)")
        ax_cr.set_ylabel("Feature")
        plt.tight_layout()
        st.pyplot(fig_cr)
        plt.close(fig_cr)

    st.divider()

    st.subheader("Interpretation & Comparison")
    st.markdown(
        f"""
        - **`thumbs_down`:** Ranks **#1 in both methods** (`{rf_imp_df.loc[rf_imp_df['Feature']=='thumbs_down', 'Importance (%)'].values[0]:.1f}%` RF importance, `r = {corr_with_target['thumbs_down']:+.2f}`). This directly confirms low-rated (`1`- and `2`-star) reviews receive dramatically more downvotes than `5`-star reviews.
        - **`best_score`:** Ranks **#2 in Random Forest** (`{rf_imp_df.loc[rf_imp_df['Feature']=='best_score', 'Importance (%)'].values[0]:.1f}%`), yet only **#4 in linear correlation** (`r = {corr_with_target['best_score']:+.2f}`). Because `best_score` can be high for both `5`-star and `0`-star (unrated) reviews while dropping for heavily downvoted `1`-star reviews, the relationship is **non-linear**—tree splits capture it, whereas linear correlation misses it.
        - **`reply_count`:** Despite `98.7%` of reviews having zero replies, `reply_count` ranks **#3 in Random Forest** (`{rf_imp_df.loc[rf_imp_df['Feature']=='reply_count', 'Importance (%)'].values[0]:.1f}%`) and **#2 in linear correlation** (`r = {corr_with_target['reply_count']:+.2f}`), confirming that critical or disputed reviews trigger more follow-up discussions.
        - **`thumbs_up`:** Ranks **#4 in Random Forest** (`{rf_imp_df.loc[rf_imp_df['Feature']=='thumbs_up', 'Importance (%)'].values[0]:.1f}%`) and **#3 in linear correlation** (`r = {corr_with_target['thumbs_up']:+.2f}`). High upvotes occur in both `5`-star and `0`-star (unrated helpful tips) reviews, so `thumbs_up` is weaker on its own than `thumbs_down` but still provides useful context alongside other engagement metrics.
        - **`user_reputation`:** Ranks **last (#5) in both methods** (`{rf_imp_df.loc[rf_imp_df['Feature']=='user_reputation', 'Importance (%)'].values[0]:.1f}%` RF importance, `r = {corr_with_target['user_reputation']:+.2f}`), as user reputation scores remain nearly constant across all star ratings and offer almost no predictive power.
        """
    )
        
    st.divider()
    
    st.subheader("Feature Selection & PCA Decision")
    st.write(
        "Because linear correlations with `stars` are weak ($|r| \\leq 0.14$) and engagement signals exhibit **non-linear** "
        "relationships—such as `best_score` ranking second in importance despite a near-zero correlation ($r = -0.03$)—filtering "
        "by linear correlation would discard informative predictors. Therefore, feature selection is guided by **Random Forest "
        "importance**, resulting in the retention of all **5 numeric predictors** (`thumbs_down`, `best_score`, `reply_count`, "
        "`thumbs_up`, and `user_reputation`), each contributing positive predictive value (`3.8%` to `45.6%`) without severe "
        "redundancy (maximum pairwise $r = 0.69$).  \n\n"
        "Furthermore, **Principal Component Analysis (PCA) is not applied**, as it is intended for high-dimensional datasets with "
        "many strongly correlated variables; transforming only 5 low-redundancy features into abstract components would sacrifice "
        "interpretability without providing meaningful dimensionality reduction."
    )
    


with tab5:
    # Classification Model

    X_train_full, X_test_full, y_train_full, y_test_full = get_train_test_data_with_text(recipe_clean)

    rf_tfidf_pipe = train_rf_tfidf_pipeline(X_train_full, y_train_full)
    y_pred_pipe = rf_tfidf_pipe.predict(X_test_full)
    test_acc = accuracy_score(y_test_full, y_pred_pipe)
    test_err = 1.0 - test_acc

    rf_tfidf_unw = train_rf_tfidf_unweighted(X_train_full, y_train_full)
    y_pred_unw = rf_tfidf_unw.predict(X_test_full)
    unw_acc = accuracy_score(y_test_full, y_pred_unw)
    unw_err = 1.0 - unw_acc

    y_pred_num = rf_fi.predict(X_test)
    num_acc = accuracy_score(y_test, y_pred_num)
    num_err = 1.0 - num_acc

    col_model, col_perf = st.columns([1.8, 1])

    with col_model:
        st.subheader("**Why Random Forest:**")
        st.markdown(
            """
            **Random Forest** is used because predictors are heavily right-skewed
            with many outliers and exhibit non-linear relationships with target (`stars`). 
            Tree-based ensembles split on feature thresholds rather than distances, so they handle
            skewed distributions and outliers naturally without requiring normalization or standardization.
            """
        )
        st.subheader("**How the Model Works:**")
        st.markdown(
            """
            Because over 70% of reviews share identical baseline engagement counts (zero votes and a default `best_score` of `100`), 
            star ratings cannot be separated using numeric metrics alone. To capture the actual content of each review alongside user 
            engagement, the **predictors** (`user_reputation`, `reply_count`, `thumbs_up`, `thumbs_down`, `best_score`) and the 
            imputed `text` column are combined inside a single `scikit-learn` `Pipeline`.  \n\n
            First, the dataset is split into an **80% training set** and a **20% test set** via **stratified sampling**. 
            Inside the pipeline, the numeric predictors are passed through **unscaled** since Random Forest is 
            insensitive to feature scales, whereas the review text is converted into numeric scores using a **Bigram `TfidfVectorizer`** 
             fitted **strictly on the training set** so vocabulary and word weights 
            never leak from unseen test data. Finally, a **Random Forest** classifier is trained on the combined features—assigning higher penalty weights to rare star classes (`0`–`4`) 
            so the model does not simply default to predicting `5` stars.
            """
        )

        st.subheader("**Test Set Performance Comparison:**")
        comp_df = pd.DataFrame(
            {
                "Model": [
                    "Random Forest",
                    "Random Forest + TF-IDF (Unweighted)",
                    "Random Forest + Bigram TF-IDF (balanced_subsample)",
                ],
                "Test Accuracy": [num_acc, unw_acc, test_acc],
                "Test Error Rate": [num_err, unw_err, test_err],
            }
        )
        def highlight_final_model(row):
            if row.name == len(comp_df) - 1:
                return ["background-color: #e3f2fd; font-weight: 600"] * len(row)
            return [""] * len(row)

        st.dataframe(
            comp_df.style.apply(highlight_final_model, axis=1).format(
                {"Test Accuracy": "{:.2%}", "Test Error Rate": "{:.2%}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("**Test Set Confusion Matrix:**")
        star_labels = sorted(recipe_clean[TARGET_COL].unique())
        cm = confusion_matrix(y_test_full, y_pred_pipe, labels=star_labels)
        fig_cm, ax_cm = plt.subplots(figsize=(6.5, 4.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=star_labels,
            yticklabels=star_labels,
            ax=ax_cm,
        )
        ax_cm.set_title("Predicted vs. Actual Star Ratings")
        ax_cm.set_xlabel("Predicted Star Rating")
        ax_cm.set_ylabel("Actual Star Rating")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)
        st.subheader("**Model Results & Key Decisions:**")
        st.markdown(
            """
            - **Why Accuracy Is ~76%:** Over `76%` of all reviews are `5`-star, while `1`- and `2`-star reviews make up only `1.5%` and `1.3%` of the dataset. Moreover, `0`-star reviews are **unrated comments** that frequently praise the recipe just like `5`-star reviews, and `4`- vs. `5`-star review wording is very similar—creating natural overlap in the confusion matrix (`217` of `339` actual `0`-star and `238` of `331` actual `4`-star reviews are predicted as `5`-star).
            - **Handling Class Imbalance:** Without class balancing, the model achieved `76.7%` overall accuracy simply by predicting `5 stars` for nearly all reviews (`~98%`) while completely ignoring lower ratings. Adjusting class weights sacrifices less than `1%` in overall accuracy but enables the model to recognize all **6 star classes**—successfully catching `48.2%` of **1-star complaints** (`27 / 56`).
            - **Why `0` Star Reviews Were Retained:** Removing `0`-star reviews raises test accuracy to `83.9%`, but only because the `5`-star majority jumps from `76.1%` to `83.9%`; in fact, minority-class detection for `1`–`4` stars slightly decreases. Keeping all `0`–`5` classes preserves the original dataset honestly and directly supports **RecipEase**'s goal of handling unrated user feedback.
            """
        )

    with col_perf:
        st.markdown("### Model Performance:")
        st.metric("Test Accuracy", f"{test_acc:.2%}")
        st.metric("Test Error Rate (1 − Accuracy)", f"{test_err:.2%}")
        st.divider()
        st.markdown(
            f"""
            **Split & Pipeline Summary**
            - **Training Set:** `{len(X_train_full):,}` reviews (`80%`)
            - **Test Set:** `{len(X_test_full):,}` reviews (`20%`)
            - **Stratified:** Yes (`stratify=y`, `random_state=7`)
            - **Scaling Applied:** None (Random Forest is scale-invariant)
            - **Imbalance Handling:** `class_weight="balanced_subsample"`
            - **TF-IDF Fitted On:** Training set only (inside `Pipeline`)
            """
        )
        st.info(
            f"The balanced Bigram TF-IDF Pipeline achieves **`{test_acc:.2%}`** test accuracy (`{test_err:.2%}` error rate) "
            "while predicting all 6 star classes instead of defaulting only to 5 stars."
        )

with tab6:
    # Make a Prediction
    
    st.write("Enter the engagement metrics and review text below to estimate a star rating. When **Predict Star Rating** is clicked, the input is processed through the exact same trained classification pipeline evaluated in the previous section, combining text patterns with user engagement signals to generate an unbiased prediction.")
    
    with st.form("prediction_form"):
        st.markdown("**Enter Review Engagement Metrics:**")
        in_c1, in_c2, in_c3 = st.columns(3)
        with in_c1:
            in_reputation = st.number_input(
                "User Reputation (`user_reputation`)",
                min_value=0,
                max_value=520,
                value=1,
                step=1,
                help="Reviewer's reputation score on Allrecipes (default baseline is 1).",
            )
            in_thumbs_up = st.number_input(
                "Thumbs Up (`thumbs_up`)",
                min_value=0,
                max_value=150,
                value=0,
                step=1,
                help="Number of upvotes received by the review.",
            )
        with in_c2:
            in_reply = st.number_input(
                "Reply Count (`reply_count`)",
                min_value=0,
                max_value=3,
                value=0,
                step=1,
                help="Number of replies to this review (typical range: 0–3).",
            )
            in_thumbs_down = st.number_input(
                "Thumbs Down (`thumbs_down`)",
                min_value=0,
                max_value=150,
                value=0,
                step=1,
                help="Number of downvotes received by the review.",
            )
        with in_c3:
            in_best_score = st.number_input(
                "Best Score (`best_score`)",
                min_value=0,
                max_value=1000,
                value=100,
                step=1,
                help="Platform ranking score (default baseline for unvoted reviews is 100).",
            )

        in_text = st.text_area(
            "Review Text (`text`)",
            value="",
            placeholder="e.g., This recipe was delicious and super easy to make! My whole family loved it.",
            height=100,
            help="Enter an English recipe review (leave blank if no text is provided).",
        )

        st.markdown(
            """
            <style>
            div[data-testid="stFormSubmitButton"] button {
                background-color: #800020;
                border-color: #800020;
                color: #ffffff;
            }
            div[data-testid="stFormSubmitButton"] button:hover {
                background-color: #5e0017;
                border-color: #5e0017;
                color: #ffffff;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        _, btn_col = st.columns([9, 1])
        with btn_col:
            submitted = st.form_submit_button("Predict Star Rating", type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "user_reputation": in_reputation,
                    "reply_count": in_reply,
                    "thumbs_up": in_thumbs_up,
                    "thumbs_down": in_thumbs_down,
                    "best_score": in_best_score,
                    "text": in_text if in_text is not None else "",
                }
            ]
        )

        pred_class = int(rf_tfidf_pipe.predict(input_df)[0])
        pred_probs = rf_tfidf_pipe.predict_proba(input_df)[0]
        classes = rf_tfidf_pipe.classes_

        prob_df = pd.DataFrame(
            {
                "Star Rating": [f"{int(c)} Stars" if int(c) > 0 else "0 Stars (Unrated)" for c in classes],
                "Probability": pred_probs,
            }
        )
        top_prob = float(pred_probs[list(classes).index(pred_class)])

        st.divider()
        st.markdown("### Result:")
        if pred_class == 0:
            pred_label = "0 Stars (Unrated Comment)"
        elif pred_class <= 2:
            pred_label = f"{pred_class} Star{'s' if pred_class > 1 else ''} (Low Rating)"
        elif pred_class <= 4:
            pred_label = f"{pred_class} Stars"
        else:
            pred_label = "5 Stars (High Rating)"

        st.markdown(
            f"""
            <div style="background-color: #fdf2f4; border: 1px solid #ebd0d6; border-left: 5px solid #800020;
                        color: #3a0a16; padding: 14px 18px; border-radius: 8px; font-size: 16px; margin-bottom: 14px;">
                <strong>Predicted Class:</strong>
                <span style="color: #800020; font-weight: 700;">{pred_label}</span> &mdash;
                Confidence: <span style="color: #800020; font-weight: 700;">{top_prob:.1%}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        st.write("")
        st.write("")

        st.write("**Predicted Class Probabilities:**")
        chart_col, rel_col = st.columns([1.3, 1])
        with chart_col:
            fig_p, ax_p = plt.subplots(figsize=(5.5, 3.0))
            bar_colors = ["#800020" if int(c) == pred_class else "#d8b4bc" for c in classes]
            ax_p.bar([str(int(c)) for c in classes], pred_probs * 100, color=bar_colors)
            ax_p.set_title("Class Probability Distribution (%)")
            ax_p.set_xlabel("Star Rating (stars)")
            ax_p.set_ylabel("Probability (%)")
            ax_p.set_ylim(0, 105)
            for idx, val in enumerate(pred_probs * 100):
                ax_p.text(idx, val + 2.5, f"{val:.1f}%", ha="center", fontsize=8.5)
            plt.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        with rel_col:
            m1, m2 = st.columns(2)
            m1.metric("Test Accuracy", f"{test_acc:.2%}")
            m2.metric("Test Error Rate", f"{test_err:.2%}")
            st.markdown(
                f"""
                <div style="background-color: #fdf6f7; border: 1px solid #ead1d7; border-left: 4px solid #800020;
                            color: #2b2b2b; padding: 12px 15px; border-radius: 8px; font-size: 14px; margin-top: 8px;">
                    <strong style="color: #800020;">How to Interpret This Prediction:</strong><br>
                    The app combines the review text you typed with the community feedback numbers above to estimate
                    the most likely star rating (from <strong>0 = unrated comment</strong> to <strong>5 = highest rating</strong>).
                    The chart on the left shows how likely each star rating is—the burgundy bar is the top prediction.<br><br>
                    <strong style="color: #800020;">How Reliable:</strong><br> When tested on thousands of real recipe reviews,
                    the app predicted the exact rating correctly about <strong>{test_acc:.0%}</strong> of the time
                    (with an error rate of <strong>{test_err:.0%}</strong>). Because 4-star, 5-star, and unrated positive
                    comments often sound very similar, predictions can occasionally overlap between them.<br><br>
                    Try changing the number of downvotes or rewriting the review with positive vs. critical wording
                    (e.g., <em>"too salty, did not work"</em> vs. <em>"delicious and easy"</em>) to see how the predicted rating changes.
                </div>
                """,
                unsafe_allow_html=True,
            )