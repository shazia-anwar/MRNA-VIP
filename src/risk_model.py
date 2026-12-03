import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

# Project folders
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "patient_records.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Required dataset columns
REQUIRED_COLUMNS = [
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score"
]

NUMERIC_COLS = ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"]
CATEGORICAL_COL = "Prior_Reaction_History"
TARGET_COL = "Reaction_Score"

def load_and_clean(path):
    # Load patient records
    df = pd.read_csv(path)
    
    # Checking that all required columns are present
    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]
    
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )
    
    # Displaying missing values before cleaning
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())
    
    # Filling missing numeric values with their median
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())
    
    # Fill missing reaction history with its most common value
    df[CATEGORICAL_COL] = df[CATEGORICAL_COL].fillna(
        df[CATEGORICAL_COL].mode()[0]
    )
    
    # Saving the cleaned dataset
    clean_path = BASE_DIR / "data" / "patient_records_clean.csv"
    df.to_csv(clean_path, index=False)
    
    print("\nCleaned dataset saved:", clean_path)
    print("\nMissing values after cleaning:")
    print(df.isnull().sum())
    
    return df

def prepare_features(df):
    # Standardize the numeric columns
    scaler = StandardScaler()
    df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
    
    # Convert reaction history into numeric values
    encoder = LabelEncoder()
    df[CATEGORICAL_COL] = encoder.fit_transform(
        df[CATEGORICAL_COL].astype(str)
    )
    
    # Select input features and target
    feature_columns = NUMERIC_COLS + [
        CATEGORICAL_COL,
        "Pre_Existing_Conditions"
    ]
    
    X = df[feature_columns]
    y = df[TARGET_COL]
    
    return X, y, scaler, encoder

def train_and_evaluate(X, y):
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    # Initialize both models
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )
    }
    
    results = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        print(f"\n{'=' * 45}")
        print(f"MODEL: {name.upper()}")
        print("=" * 45)
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        # Calculate F1-score
        f1 = f1_score(y_test, predictions, zero_division=0)
        
        print("\nClassification Report:")
        report = classification_report(
            y_test,
            predictions,
            zero_division=0
        )
        print(report)
        
        print("Confusion Matrix:")
        matrix = confusion_matrix(y_test, predictions)
        print(matrix)
        
        # Save classification report
        report_path = FIGURES_DIR / f"{name}_classification_report.txt"
        report_path.write_text(report, encoding="utf-8")
        
        # Save confusion matrix figure
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix
        )
        display.plot(cmap="Blues")
        plt.title(f"{name.replace('_', ' ').title()} Confusion Matrix")
        plt.tight_layout()
        
        figure_path = FIGURES_DIR / f"{name}_confusion_matrix.png"
        plt.savefig(figure_path)
        plt.close()
        
        results[name] = {
            "model": model,
            "f1_score": f1
        }
        
        print(f"F1-score: {f1:.4f}")
    
    return results


if __name__ == "__main__":
    # Loading and cleaning patient data
    df = load_and_clean(DATA_PATH)
    
    # Prepare model features
    X, y, scaler, encoder = prepare_features(df)
    
    # Train and evaluate both models
    results = train_and_evaluate(X, y)
    
    # Selecting the model with the higher F1-score
    best_model_name = max(
        results,
        key=lambda name: results[name]["f1_score"]
    )
    
    best_model = results[best_model_name]["model"]
    
    # Saving the selected model
    model_path = OUTPUT_DIR / "risk_model.joblib"
    joblib.dump(best_model, model_path)
    
    # Save preprocessing objects
    joblib.dump(scaler, OUTPUT_DIR / "standard_scaler.joblib")
    joblib.dump(encoder, OUTPUT_DIR / "label_encoder.joblib")
    
    print("Scaler and encoder saved successfully.")
    
    # Display model comparison
    print("\nMODEL COMPARISON")
    print("-" * 35)
    
    for name, result in results.items():
        print(f"{name}: F1-score = {result['f1_score']:.4f}")
    
    print(f"\nSelected model: {best_model_name}")
    print("Best model saved at:", model_path)
    
    # Save a short comparison report
    comparison = (
        f"Logistic Regression F1-score: "
        f"{results['logistic_regression']['f1_score']:.4f}\n"
        f"Random Forest F1-score: "
        f"{results['random_forest']['f1_score']:.4f}\n\n"
        f"Selected model: {best_model_name}\n\n"
        f"The model with the higher test F1-score was selected. "
        f"F1-score balances precision and recall, making it useful "
        f"for comparing the two classification models."
    )
    
    comparison_path = OUTPUT_DIR / "model_comparison.txt"
    comparison_path.write_text(comparison, encoding="utf-8")
    
    print("\nModel comparison saved:", comparison_path)
