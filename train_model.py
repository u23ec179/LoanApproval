import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


DATA_PATH = "2 loan_approval_data.csv"
MODEL_PATH = "loan_model.joblib"


def build_model():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=['Applicant_ID'])

    for col in df.columns:
        if col == 'Loan_Approved':
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    categorical_cols = [col for col in df.columns if col != 'Loan_Approved' and not pd.api.types.is_numeric_dtype(df[col])]
    numerical_cols = [col for col in df.columns if col != 'Loan_Approved' and pd.api.types.is_numeric_dtype(df[col])]

    X = df.drop(columns=['Loan_Approved'])
    y = df['Loan_Approved']

    le = LabelEncoder()
    y = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='mean')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, numerical_cols), ('cat', categorical_transformer, categorical_cols)])
    model = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', LogisticRegression(max_iter=1000))])

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print('Accuracy:', round(accuracy_score(y_test, preds), 3))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, 'label_encoder.joblib')


if __name__ == '__main__':
    build_model()
