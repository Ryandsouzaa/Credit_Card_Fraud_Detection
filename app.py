import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --- Page Configuration ---
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Load Assets ---
# Load models and scaler once at the start to improve performance
@st.cache_resource
def load_assets():
    models = {
        "Random Forest + SMOTE": joblib.load('model_rf_smote.pkl'),
        "XGBoost + SMOTE": joblib.load('model_xgb_smote.pkl'),
        "XGBoost + ADASYN": joblib.load('model_xgb_adasyn.pkl')
    }
    df = pd.read_csv('creditcard.csv')
    # We need the test data to show metrics. In a real app, this would be new data.
    # For simplicity, we recreate the split here.
    from sklearn.model_selection import train_test_split
    df['scaled_Amount'] = joblib.load('scaler.pkl').transform(df['Amount'].values.reshape(-1, 1))
    df_processed = df.drop(['Time', 'Amount'], axis=1)
    X = df_processed.drop('Class', axis=1)
    y = df_processed['Class']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return models, df, X_test, y_test

models, df, X_test, y_test = load_assets()
CHAMPION_MODEL_NAME = "XGBoost + SMOTE"


# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Project Introduction", "Exploratory Data Analysis", "Model Performance Comparison", "Inside the Champion Model (XAI)"])

# --- Page 1: Project Introduction ---
if page == "Project Introduction":
    st.title("Credit Card Fraud Detection Mini-Project")
   
    st.markdown("""
    **Problem Statement:** The goal of this project is to build an effective machine learning model to detect fraudulent credit card transactions. 
    This is a classic example of a class imbalance problem, where the number of fraudulent transactions is extremely low compared to legitimate ones.

    """)
    fraud_percentage = (df['Class'].value_counts()[1] / df['Class'].value_counts().sum()) * 100
    st.warning(f"Only **{fraud_percentage:.4f}%** of the transactions in this dataset are fraudulent. This severe imbalance means that standard accuracy is a misleading metric.")
    
    fig, ax = plt.subplots()
    sns.countplot(x='Class', data=df, ax=ax)
    ax.set_title('Class Distribution (0: Normal | 1: Fraud)')
    st.pyplot(fig)

# --- Page 2: Exploratory Data Analysis ---
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    st.markdown("Understanding the characteristics of our data before modeling.")
    
    st.subheader("Distribution of Transaction Time and Amount")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4))
    sns.histplot(df['Time'], bins=50, ax=ax1, kde=True).set_title('Distribution of Transaction Time')
    sns.histplot(df['Amount'], bins=50, ax=ax2, kde=True).set_title('Distribution of Transaction Amount')
    st.pyplot(fig)

    if st.checkbox("Show full dataset summary"):
        st.write(df.describe())

# --- Page 3: Model Performance Comparison ---
elif page == "Model Performance Comparison":
    st.title("Model Performance Comparison")
    st.markdown("We trained three advanced models to tackle the class imbalance problem. Here's how they stack up.")

    # Create a DataFrame for the metrics
    metrics_data = []
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        fraud_metrics = report['1'] # '1' is the label for fraud
        metrics_data.append({
            "Model": model_name,
            "Recall": fraud_metrics['recall'],
            "Precision": fraud_metrics['precision'],
            "F1-Score": fraud_metrics['f1-score']
        })
    metrics_df = pd.DataFrame(metrics_data).set_index("Model")

    st.subheader("Fraud Detection Metrics")
    st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'))

    st.subheader("Visual Comparison")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    metrics_df[['Recall', 'F1-Score']].plot(kind='bar', ax=ax[0]).set_title('Recall and F1-Score Comparison')
    metrics_df[['Precision']].plot(kind='bar', ax=ax[1], color='orange').set_title('Precision Comparison')
    st.pyplot(fig)

    st.subheader("Detailed Confusion Matrix")
    selected_model = st.selectbox("Select a model to view its confusion matrix", list(models.keys()))
    y_pred_selected = models[selected_model].predict(X_test)
    cm = confusion_matrix(y_test, y_pred_selected)
    
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix - {selected_model}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)


# --- Page 4: Inside the Better Model (XAI) ---
elif page == "Inside the Better Model (XAI)":
    st.title("Inside the Better Model (XAI)")
    st.success(f"**Our Better Model:** `{CHAMPION_MODEL_NAME}` was chosen for its highest recall, meaning it is the best at identifying actual fraud.")

    st.subheader("Global Feature Importance")
    st.markdown("What features does our model care about most? This plot shows the overall impact of each feature.")
    st.image('shap_summary_plot.png')
    st.markdown("""
    **Interpretation:**
    - Features are ranked by importance from top to bottom.
    - **V14, V4, and V12** are the most influential features.
    - For `V14`, low values (blue dots) have a high positive SHAP value, meaning they strongly push the model to predict **Fraud**.
    """)

    st.subheader("Explanation of a Single Fraud Prediction")
    st.markdown("Why was a specific transaction flagged as fraudulent? This plot breaks down a single prediction.")
    st.image('shap_force_plot.png')
    st.markdown("""
    **Interpretation:**
    - The **red features** (`V14`, `V17`, etc.) are the evidence pushing the model's prediction towards **Fraud**.
    - The **blue features** (`V8`, `V2`, etc.) are pushing the prediction towards **Normal**.
    - The final prediction is the result of this 'tug-of-war'. In this case, the red features won, resulting in a confident fraud prediction.
    """)