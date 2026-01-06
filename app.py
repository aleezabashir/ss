import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, r2_score, confusion_matrix
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor
)
import io

# ================== PAGE CONFIG ==================
st.set_page_config(page_title="🤖 Neon AutoML Pro", layout="wide", page_icon="🤖")

# ================== CSS STYLING ==================
st.markdown("""
<style>
body, .stApp, .block-container {background-color: #0B0B14; color: #FFFFFF; font-family: 'Inter','Poppins',sans-serif;}
h1, h2, h3, h4, h5, h6 {color: #7C5CFF !important;}
section[data-testid="stSidebar"] {background-color: #0F0F1A !important; color: #FFFFFF !important;}
section[data-testid="stSidebar"] * {color: #FFFFFF !important;}
div[data-testid="stFileUploader"] > div {background-color:#0F0F1A !important; border: 1px solid #7C5CFF !important; border-radius: 18px !important; padding: 26px !important; box-shadow: 0 0 20px rgba(124,92,255,0.4);}
div[data-testid="stFileUploader"] span, div[data-testid="stFileUploader"] p {color: #FFFFFF !important; font-weight: 600 !important;}
div[data-testid="stFileUploader"] button {background: linear-gradient(135deg,#7C5CFF,#9A84FF) !important; color: white !important; border-radius: 12px !important; box-shadow: 0 0 15px rgba(124,92,255,0.6) !important; font-weight: 600 !important;}
div.stButton > button, div.stDownloadButton > button {background: linear-gradient(135deg,#7C5CFF,#9A84FF) !important; color: white !important; border-radius: 14px !important; padding: 0.7em 1.4em !important; font-weight: 600 !important; box-shadow: 0 0 25px rgba(124,92,255,0.6) !important;}
div.stButton > button:hover {transform: translateY(-2px) !important; box-shadow: 0 0 40px rgba(124,92,255,0.9) !important;}
.hero-card {background: #0B0B14; color: #7C5CFF !important; padding: 42px; border-radius: 26px; box-shadow: 0 0 40px rgba(124,92,255,0.9); text-align: center;}
.card, .section-card {background-color: #0F0F1A; border: 1px solid #7C5CFF; border-radius: 18px; padding: 22px; box-shadow: 0 0 25px rgba(124,92,255,0.4); margin-bottom: 22px;}
.metric {background: #0F0F1A; color: #7C5CFF; padding: 22px; border-radius: 16px; text-align: center; font-weight: 700; box-shadow: 0 0 30px rgba(124,92,255,0.8);}
.stDataFrame, table {background-color: #0F0F1A; border: 1px solid #7C5CFF; color: #FFFFFF;}
</style>
""", unsafe_allow_html=True)

# ================== HERO ==================
st.markdown("""
<div class="hero-card">
<h1>🤖 Neon AutoML Pro</h1>
<p style="font-size:18px; opacity:0.9;">Advanced ML Dashboard with Leaderboard, Feature Insights & Interactive Charts</p>
</div>
""", unsafe_allow_html=True)

# ================== SIDEBAR ==================
st.sidebar.markdown('<div class="section-card">', unsafe_allow_html=True)
file = st.sidebar.file_uploader("📂 Upload Dataset (CSV/XLSX)", type=["csv","xlsx"])
st.sidebar.subheader("🧠 Problem Type")
problem_mode = st.sidebar.radio("Mode", ["Auto Detect", "Classification", "Regression"])
st.sidebar.subheader("🔧 Model Settings")
test_size = st.sidebar.slider("Test Size (%)", 10, 40, 20)
n_neighbors = st.sidebar.slider("KNN Neighbors", 1, 20, 5)
max_depth = st.sidebar.slider("Tree Depth", 2, 20, 5)
n_estimators = st.sidebar.slider("Estimators", 50, 500, 100, step=50)
st.sidebar.subheader("📊 Evaluation Options")
show_feature_importance = st.sidebar.checkbox("Show Feature Importance", True)
show_confusion = st.sidebar.checkbox("Show Confusion / Predicted vs Actual", True)
st.sidebar.markdown('</div>', unsafe_allow_html=True)

# ================== FUNCTIONS ==================
def detect_task(y):
    return "classification" if y.dtype=='object' or y.nunique()<=20 else "regression"

def preprocess(df, target):
    X = df.drop(columns=[target])
    y = df[target]
    
    num_cols = X.select_dtypes(include=["int64","float64"]).columns
    cat_cols = X.select_dtypes(include=["object","category"]).columns

    if len(num_cols):
        X[num_cols] = StandardScaler().fit_transform(SimpleImputer(strategy="mean").fit_transform(X[num_cols]))
    
    if len(cat_cols):
        enc = OneHotEncoder(drop="first", sparse_output=False)
        X_cat = enc.fit_transform(SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols]))
        X = pd.concat([X.drop(columns=cat_cols),
                       pd.DataFrame(X_cat, columns=enc.get_feature_names_out(cat_cols))], axis=1)
    return X, y

# ================== MAIN ==================
if file:
    df = pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)
    target = st.selectbox("🎯 Select Target Column", df.columns)

    X, y = preprocess(df, target)
    task = detect_task(y) if problem_mode=="Auto Detect" else problem_mode.lower()
    st.info(f"Detected Task: {task.upper()}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 EDA","🧠 AutoML","🏆 Leaderboard","📥 Predict New Data"])

    # ================== EDA ==================
    with tab1:
        with st.expander("Dataset Preview"):
            st.dataframe(df.head())
        with st.expander("Data Info"):
            buffer = io.StringIO()
            df.info(buf=buffer)
            st.text(buffer.getvalue())
        with st.expander("Statistical Summary"):
            st.dataframe(df.describe().T)
        with st.expander("Missing Values"):
            st.dataframe(df.isnull().sum())
        num_cols = df.select_dtypes(include=["int64","float64"]).columns
        if len(num_cols)>1:
            with st.expander("Correlation Heatmap"):
                corr = df[num_cols].corr()
                fig = px.imshow(corr, text_auto=True, color_continuous_scale="Purples")
                st.plotly_chart(fig)

    # ================== AUTO ML ==================
    with tab2:
        if st.button("🚀 Run AutoML"):
            models = {}
            if task=="classification":
                models = {
                    "Logistic Regression": LogisticRegression(max_iter=500),
                    "Random Forest": RandomForestClassifier(n_estimators=n_estimators),
                    "Gradient Boosting": GradientBoostingClassifier(n_estimators=n_estimators),
                    "Decision Tree": DecisionTreeClassifier(max_depth=max_depth),
                    "KNN Classifier": KNeighborsClassifier(n_neighbors=n_neighbors),
                    "Extra Trees": ExtraTreesClassifier(n_estimators=n_estimators),
                    "AdaBoost": AdaBoostClassifier(n_estimators=n_estimators)
                }
            else:
                models = {
                    "Linear Regression": LinearRegression(),
                    "Random Forest": RandomForestRegressor(n_estimators=n_estimators),
                    "Gradient Boosting": GradientBoostingRegressor(n_estimators=n_estimators),
                    "Decision Tree": DecisionTreeRegressor(max_depth=max_depth),
                    "KNN Regressor": KNeighborsRegressor(n_neighbors=n_neighbors),
                    "Ridge Regression": Ridge(),
                    "Extra Trees": ExtraTreesRegressor(n_estimators=n_estimators),
                    "AdaBoost": AdaBoostRegressor(n_estimators=n_estimators)
                }

            leaderboard = []
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    score = f1_score(y_test.astype(str), preds.astype(str), average="weighted") if task=="classification" else r2_score(y_test, preds)
                    leaderboard.append((name, score, model))
                except Exception as e:
                    st.warning(f"{name} failed: {e}")

            leaderboard.sort(key=lambda x: x[1], reverse=True)
            st.session_state['leaderboard'] = leaderboard
            st.session_state['X'] = X
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test

            st.success(f"Top Model: {leaderboard[0][0]} ({round(leaderboard[0][1],4)})")

    # ================== LEADERBOARD ==================
    with tab3:
        if 'leaderboard' in st.session_state:
            leaderboard = st.session_state['leaderboard']
            st.markdown("<div class='card'>🏆 Top 3 Models</div>", unsafe_allow_html=True)
            for i, (name, score, model) in enumerate(leaderboard[:3]):
                st.markdown(f"### {i+1}. {name} - Score: {round(score,4)}")
                # Feature importance
                if show_feature_importance:
                    if hasattr(model, "feature_importances_"):
                        fi = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_}).sort_values(by="Importance", ascending=False).head(10)
                        st.bar_chart(fi.set_index("Feature"))
                    elif hasattr(model, "coef_"):
                        fi = pd.DataFrame({"Feature": X.columns, "Importance": model.coef_}).sort_values(by="Importance", ascending=False).head(10)
                        st.bar_chart(fi.set_index("Feature"))
                # Confusion / Regression
                preds = model.predict(st.session_state['X_test'])
                if task=="classification" and show_confusion:
                    cm = confusion_matrix(st.session_state['y_test'].astype(str), preds.astype(str))
                    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Purples")
                    st.plotly_chart(fig)
                elif task=="regression" and show_confusion:
                    fig = px.scatter(x=st.session_state['y_test'], y=preds, labels={'x':'Actual','y':'Predicted'})
                    fig.add_shape(type="line", x0=min(st.session_state['y_test']), y0=min(st.session_state['y_test']),
                                  x1=max(st.session_state['y_test']), y1=max(st.session_state['y_test']),
                                  line=dict(color="purple", dash="dash"))
                    st.plotly_chart(fig)

    # ================== PREDICT NEW DATA ==================
    with tab4:
        if 'leaderboard' in st.session_state:
            new_file = st.file_uploader("Upload CSV for Predictions", type=["csv"], key="newfile")
            if new_file is not None:
                new_df = pd.read_csv(new_file)
                X = st.session_state['X']
                for col in new_df.select_dtypes(include=["int64","float64"]).columns:
                    new_df[col].fillna(new_df[col].mean(), inplace=True)
                for col in new_df.select_dtypes(include=["object","category"]).columns:
                    new_df[col].fillna(new_df[col].mode()[0], inplace=True)
                missing_cols = set(X.columns) - set(new_df.columns)
                for col in missing_cols:
                    new_df[col] = 0
                extra_cols = set(new_df.columns) - set(X.columns)
                if extra_cols:
                    st.warning(f"Extra columns ignored: {extra_cols}")
                new_df = new_df[X.columns]

                # Predict top 3 models
                for i, (name, score, model) in enumerate(st.session_state['leaderboard'][:3]):
                    preds = model.predict(new_df)
                    new_df[f"Prediction_{i+1}_{name}"] = preds
                st.dataframe(new_df.head())
                st.download_button("📥 Download Predictions CSV", new_df.to_csv(index=False), "predictions_top3.csv")









