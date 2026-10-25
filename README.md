<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:134e5e,50:1b6b5a,100:71b280&height=220&section=header&text=Loan%20Approval%20Predictor&fontSize=56&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=An%20end-to-end%20ML%20pipeline%20with%20a%20Streamlit%20app%20for%20instant%20loan%20decisions&descAlignY=60&descSize=17" alt="Loan Approval banner" />

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=900&color=2ECC71&center=true&vCenter=true&width=760&lines=Enter+applicant+details.+Get+an+instant+decision.;18+features+%E2%86%92+scikit-learn+pipeline+%E2%86%92+prediction;From+raw+CSV+to+a+deployed+Streamlit+app" alt="Typing SVG" />
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

[🚀 Live App](#) · [📓 Notebook](credit_wise.ipynb) · [🐛 Report Bug](https://github.com/u23ec179/LoanApproval/issues)

</div>

---

## 📑 Table of Contents

- [About](#-about)
- [Features](#-features)
- [Project Pipeline](#-project-pipeline)
- [Input Features](#-input-features)
- [Model Pipeline](#-model-pipeline)
- [App Architecture](#-app-architecture)
- [Example](#-example)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Retrain the Model](#-retrain-the-model)
- [Tech Stack](#-tech-stack)
- [Responsible Use](#-responsible-use)
- [Roadmap](#-roadmap)
- [Author](#-author)

---

## 🎯 About

Banks review thousands of loan applications, and a first-pass decision based on an applicant's profile can save time. **Loan Approval Predictor** is a machine learning project that takes **18 details about an applicant** (income, credit score, debt-to-income ratio, savings, collateral, loan amount and more) and predicts whether the loan is **likely to be approved or rejected**.

The project covers the full ML workflow: data cleaning and exploration in a notebook, a reproducible **scikit-learn pipeline** for training, a saved model, and a **Streamlit web app** anyone can use without writing code.

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 📊 | **Exploratory Notebook** | `credit_wise.ipynb` walks through data exploration and model building |
| 🧹 | **Automated Cleaning** | Median imputation for numeric columns, mode imputation for categorical ones |
| ⚙️ | **Single ML Pipeline** | Imputing, scaling, encoding and classification in one scikit-learn `Pipeline` |
| 🤖 | **Logistic Regression Model** | Fast, interpretable baseline for a binary approve / reject decision |
| 💾 | **Saved Artifacts** | Trained model and label encoder stored with `joblib` for instant reuse |
| 🖥️ | **Streamlit App** | Clean two-column form with validated inputs and a clear result message |
| 🔁 | **One-command Retraining** | `python train_model.py` rebuilds and re-saves the model |

---

## 🔄 Project Pipeline

```mermaid
flowchart LR
    A[(📄 loan_approval_data.csv)] --> B[🧹 Clean<br/>drop ID · fill missing]
    B --> C[🔀 Train / Test split<br/>80 / 20]
    C --> D[⚙️ Preprocess<br/>scale · encode]
    D --> E[🤖 Logistic Regression]
    E --> F[📈 Evaluate<br/>accuracy]
    E --> G[💾 loan_model.joblib]
    G --> H[🖥️ Streamlit app]
    H --> I([✅ Approved / ❌ Rejected])

    style A fill:#134e5e,stroke:#71b280,color:#fff
    style E fill:#1b6b5a,stroke:#2ECC71,color:#fff
    style G fill:#134e5e,stroke:#71b280,color:#fff
    style H fill:#1b6b5a,stroke:#2ECC71,color:#fff
    style I fill:#0b3d2e,stroke:#2ECC71,color:#fff
```

---

## 🧾 Input Features

The model uses **18 features** grouped below. The target column is `Loan_Approved`, and `Applicant_ID` is dropped before training.

```mermaid
mindmap
  root((Loan<br/>Application))
    Financial
      Applicant_Income
      Coapplicant_Income
      Savings
      Collateral_Value
      DTI_Ratio
      Credit_Score
      Existing_Loans
    Loan Details
      Loan_Amount
      Loan_Term
      Loan_Purpose
    Applicant Profile
      Age
      Gender
      Marital_Status
      Dependents
      Education_Level
    Work & Location
      Employment_Status
      Employer_Category
      Property_Area
```

| Type | Columns |
|---|---|
| **Numeric** | `Applicant_Income`, `Coapplicant_Income`, `Age`, `Dependents`, `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term` |
| **Categorical** | `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Education_Level`, `Gender`, `Employer_Category` |
| **Target** | `Loan_Approved` (encoded to 0 / 1 with `LabelEncoder`) |

---

## 🧠 Model Pipeline

Everything runs inside one scikit-learn `Pipeline`, so the exact same preprocessing is applied at training time and at prediction time. This avoids train/serve mismatch.

```mermaid
flowchart TB
    X[Raw applicant features] --> CT{ColumnTransformer}

    CT -->|numeric columns| N1[SimpleImputer<br/>strategy = mean]
    N1 --> N2[StandardScaler]

    CT -->|categorical columns| C1[SimpleImputer<br/>strategy = most_frequent]
    C1 --> C2[OneHotEncoder<br/>handle_unknown = ignore]

    N2 --> M[Combined feature matrix]
    C2 --> M
    M --> LR[LogisticRegression<br/>max_iter = 1000]
    LR --> Y([Prediction: 0 or 1])

    style CT fill:#1b6b5a,stroke:#2ECC71,color:#fff
    style LR fill:#134e5e,stroke:#71b280,color:#fff
```

| Setting | Value |
|---|---|
| Algorithm | Logistic Regression |
| Train / test split | 80 / 20, `random_state=42` |
| Missing values | Median (numeric) · Mode (categorical) before the split, plus imputers inside the pipeline |
| Scaling | `StandardScaler` on numeric columns |
| Encoding | `OneHotEncoder` on categorical columns |
| Metric | Accuracy, printed after training |
| Test accuracy | **XX.X%** <!-- TODO: run train_model.py and paste the printed accuracy --> |

---

## 🏗️ App Architecture

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant S as Streamlit UI (app.py)
    participant D as Dataset CSV
    participant M as loan_model.joblib

    S->>D: Load data once (cached)
    S->>M: Load trained pipeline once (cached)
    D-->>S: Dropdown options (e.g. Loan_Purpose values)
    U->>S: Fill the form, click Predict
    S->>S: Build a 1-row DataFrame with 18 features
    S->>M: model.predict(row)
    M-->>S: 0 or 1
    alt prediction is 1
        S-->>U: ✅ Loan is likely to be approved
    else prediction is 0
        S-->>U: ⚠️ Loan is likely to be rejected
    end
```

Dropdown choices are read straight from the dataset, so the app always offers valid category values. The model and data are loaded with `st.cache_resource`, so they are read once and reused across interactions.

---

## 🧪 Example

### Example input

> Values below are an illustrative applicant. Categorical options come from your dataset.

| Field | Value |
|---|---|
| Applicant Income | 85,000 |
| Coapplicant Income | 30,000 |
| Age | 34 |
| Credit Score | 780 |
| DTI Ratio | 18.0 |
| Savings | 120,000 |
| Collateral Value | 400,000 |
| Loan Amount | 250,000 |
| Loan Term (months) | 60 |
| Existing Loans | 1 |
| Dependents | 1 |
| Employment Status | *(a value from the dataset)* |
| Loan Purpose | *(a value from the dataset)* |

### Example output

```text
✅ Prediction: Loan is likely to be approved
```

A weaker profile, for example a low credit score, a high DTI ratio and a large loan relative to income, is expected to produce:

```text
⚠️ Prediction: Loan is likely to be rejected
```

### Use the model from Python

```python
import joblib
import pandas as pd

model = joblib.load("loan_model.joblib")

applicant = pd.DataFrame([{
    "Applicant_Income": 85000,
    "Coapplicant_Income": 30000,
    "Employment_Status": "Salaried",      # use a value present in your dataset
    "Age": 34,
    "Marital_Status": "Married",          # use a value present in your dataset
    "Dependents": 1,
    "Credit_Score": 780,
    "Existing_Loans": 1,
    "DTI_Ratio": 18.0,
    "Savings": 120000,
    "Collateral_Value": 400000,
    "Loan_Amount": 250000,
    "Loan_Term": 60,
    "Loan_Purpose": "Home",               # use a value present in your dataset
    "Property_Area": "Urban",             # use a value present in your dataset
    "Education_Level": "Graduate",        # use a value present in your dataset
    "Gender": "Male",                     # use a value present in your dataset
    "Employer_Category": "Private",       # use a value present in your dataset
}])

prediction = model.predict(applicant)[0]
print("Approved" if prediction == 1 else "Rejected")
```

---

## 📁 Project Structure

```text
LoanApproval/
├── 2 loan_approval_data.csv   # Dataset
├── credit_wise.ipynb          # EDA and model experimentation
├── train_model.py             # Reproducible training script
├── app.py                     # Streamlit web app
├── loan_model.joblib          # Trained pipeline
├── label_encoder.joblib       # Target label encoder
├── requirements.txt           # Dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher

### Install and run

```bash
# 1. Clone
git clone https://github.com/u23ec179/LoanApproval.git
cd LoanApproval

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

Streamlit opens the app at `http://localhost:8501`.

---

## 🔁 Retrain the Model

```bash
python train_model.py
```

This cleans the data, trains the pipeline, prints the test accuracy, and overwrites `loan_model.joblib` and `label_encoder.joblib`.

---

## 🧰 Tech Stack

<div align="center">

| Purpose | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, LogisticRegression) |
| Model persistence | joblib |
| Web app | Streamlit |
| Experimentation | Jupyter Notebook |

</div>

---

## ⚖️ Responsible Use

This is an educational project, not a production credit-scoring system.

- Predictions are **estimates from a statistical model** trained on one dataset, not financial advice.
- Real lending decisions need regulatory-grade validation, explainability and human review.
- The model includes personal attributes such as `Gender` and `Marital_Status`. In real credit decisions, using such attributes can be unfair or illegal, so a production version should run a **fairness audit** and likely remove or constrain them.

---

## 🗺️ Roadmap

- [x] Data cleaning and exploration
- [x] End-to-end scikit-learn pipeline
- [x] Streamlit prediction app
- [ ] Compare models (Random Forest, XGBoost, Gradient Boosting)
- [ ] Add precision, recall, F1 and ROC-AUC
- [ ] Show prediction probability and key factors in the app
- [ ] Fairness and bias analysis
- [ ] Deploy on Streamlit Community Cloud

---

## 👨‍💻 Author

<div align="center">

**Deepak Sharma**
B.E. Electronics & Communication, SVNIT Surat (2023–2027)
Full-Stack Developer · ML Enthusiast

[![LinkedIn](https://img.shields.io/badge/-LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/deepaksharma-0b74b631b)
[![GitHub](https://img.shields.io/badge/-GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/u23ec179)
[![Gmail](https://img.shields.io/badge/-Gmail-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:deepakbagdadj@gmail.com)

⭐ If you found this project useful, please give it a star!

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:71b280,50:1b6b5a,100:134e5e&height=100&section=footer" alt="footer" />

</div>
