import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

# PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "patient_records_clean.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

MODEL_PATH = OUTPUT_DIR / "risk_model.joblib"
SCALER_PATH = OUTPUT_DIR / "standard_scaler.joblib"
ENCODER_PATH = OUTPUT_DIR / "label_encoder.joblib"

ATTENTION_PATH = FIGURES_DIR / "attention_heatmap.png"

LATENCY_PATH = REPORT_DIR / "report_generation_metrics.json"

DASHBOARD_PATH = FIGURES_DIR / "dashboard.png"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# LOAD MODEL AND TEST DATA
def load_model_and_test_data():
    """Load the trained model and reconstruct test data."""
    
    df = pd.read_csv(DATA_PATH)
    
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    
    numerical_features = [
        "Age",
        "Biomarker_Level",
        "Vaccine_Dose_mcg"
    ]
    
    categorical_feature = "Prior_Reaction_History"
    
    target = "Reaction_Score"
    
    df[numerical_features] = scaler.transform(
        df[numerical_features]
    )
    
    df[categorical_feature] = encoder.transform(
        df[categorical_feature].astype(str)
    )
    
    feature_columns = [
        "Age",
        "Biomarker_Level",
        "Vaccine_Dose_mcg",
        "Prior_Reaction_History",
        "Pre_Existing_Conditions"
    ]
    
    X = df[feature_columns]
    y = df[target]
    
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    return model, X_test, y_test

# CREATE ROC CURVE
def create_roc_curve(ax):
    """Plot the ROC curve for the selected model."""
    
    model, X_test, y_test = load_model_and_test_data()
    
    probabilities = model.predict_proba(X_test)[:, 1]
    
    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )
    
    roc_auc = auc(fpr, tpr)
    
    ax.plot(
        fpr,
        tpr,
        label=f"Selected Model (AUC = {roc_auc:.3f})"
    )
    
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )
    
    ax.set_title("Panel A: ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

# DISPLAY ATTENTION HEATMAP
def create_attention_heatmap(ax):
    """Display the saved self-attention heatmap."""
    
    if not ATTENTION_PATH.exists():
        ax.text(
            0.5,
            0.5,
            "Attention heatmap not found",
            ha="center",
            va="center"
        )
        
        ax.set_title("Panel B: Self-Attention Heatmap")
        ax.axis("off")
        
        return
    
    image = plt.imread(ATTENTION_PATH)
    
    ax.imshow(image)
    
    ax.set_title("Panel B: Self-Attention Heatmap")
    
    ax.axis("off")

# CREATE LATENCY COMPARISON
def create_latency_chart(ax):
    """Compare RAG retrieval and LLM report-generation latency."""
    
    if not LATENCY_PATH.exists():
        raise FileNotFoundError(
            "Latency metrics file not found: "
            f"{LATENCY_PATH}\n"
            "Run the updated report_generator.py first."
        )
    
    with open(
        LATENCY_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metrics = json.load(file)
    
    rag_latency = metrics["rag_retrieval_seconds"]
    llm_latency = metrics["llm_generation_seconds"]
    
    labels = [
        "RAG Retrieval",
        "LLM Report Generation"
    ]
    
    values = [
        rag_latency,
        llm_latency
    ]
    
    bars = ax.bar(
        labels,
        values
    )
    
    ax.set_title("Panel C: Latency Comparison")
    ax.set_ylabel("Time (seconds)")
    
    ax.tick_params(
        axis="x",
        rotation=12
    )
    
    ax.grid(
        axis="y",
        alpha=0.3
    )
    
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}s",
            ha="center",
            va="bottom"
        )

# DASHBOARD
def create_dashboard():
    """Create the three-panel project dashboard."""
    
    print("Creating mRNA-VIP dashboard...")
    
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 6)
    )
    
    create_roc_curve(axes[0])
    
    create_attention_heatmap(axes[1])
    
    create_latency_chart(axes[2])
    
    fig.suptitle(
        "mRNA-VIP - Clinical Safety and Dosage Intelligence",
        fontsize=15,
        fontweight="bold"
    )
    
    plt.tight_layout(
        rect=[0, 0, 1, 0.92]
    )
    
    plt.savefig(
        DASHBOARD_PATH,
        dpi=300,
        bbox_inches="tight"
    )
    
    print("\nDashboard saved successfully:")
    print(DASHBOARD_PATH)
    
    plt.show()

if __name__ == "__main__":
    create_dashboard()
