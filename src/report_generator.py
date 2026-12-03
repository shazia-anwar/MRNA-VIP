import os
import json
import pandas as pd
import joblib
import time

from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from .schemas import (
        PatientSafetyReport,
        PatientRiskAssessment
    )
    from .rag_index import load_vector_store, query_guidelines

except ImportError:
    from schemas import (
        PatientSafetyReport,
        PatientRiskAssessment
    )
    from rag_index import load_vector_store, query_guidelines

# PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "patient_records_clean.csv"
MODEL_PATH = BASE_DIR / "outputs" / "risk_model.joblib"
SCALER_PATH = BASE_DIR / "outputs" / "standard_scaler.joblib"
ENCODER_PATH = BASE_DIR / "outputs" / "label_encoder.joblib"

REPORT_DIR = BASE_DIR / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# LOAD PATIENT DATA
def load_patient_data():
    """Load cleaned patient dataset."""
    
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )
    
    return pd.read_csv(DATA_PATH)

# PREDICT PATIENT RISK
def predict_patient_risk(patient, model):
    """Predict patient risk using saved preprocessing objects."""
    
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    
    numerical_features = [
        "Age",
        "Biomarker_Level",
        "Vaccine_Dose_mcg"
    ]
    
    sample = pd.DataFrame([patient])
    
    sample[numerical_features] = scaler.transform(
        sample[numerical_features]
    )
    
    sample["Prior_Reaction_History"] = encoder.transform(
        sample["Prior_Reaction_History"].astype(str)
    )
    
    feature_columns = [
        "Age",
        "Biomarker_Level",
        "Vaccine_Dose_mcg",
        "Prior_Reaction_History",
        "Pre_Existing_Conditions"
    ]
    
    sample = sample[feature_columns]
    
    prediction = int(model.predict(sample)[0])
    
    probabilities = model.predict_proba(sample)[0]
    
    class_index = list(model.classes_).index(prediction)
    
    confidence = float(probabilities[class_index])
    
    risk_level = (
        "Elevated predicted reaction risk"
        if prediction == 1
        else "Lower predicted reaction risk"
    )
    
    return prediction, confidence, risk_level

# RETRIEVE RELEVANT GUIDELINES USING RAG
def retrieve_guidelines(patient):
    """Retrieve relevant guideline passages using targeted queries."""
    
    vector_store = load_vector_store()
    
    age = int(patient["Age"])
    biomarker = float(patient["Biomarker_Level"])
    dose = float(patient["Vaccine_Dose_mcg"])
    
    prior_reaction = str(
        patient["Prior_Reaction_History"]
    )
    
    conditions = int(
        patient["Pre_Existing_Conditions"]
    )
    
    if age < 5:
        age_query = (
            "Dosing guidance for children below 5 years "
            "and pediatric product requirements."
        )
    
    elif age <= 11:
        age_query = (
            "Dosing guidance for children aged 5 to 11 years "
            "and intermediate pediatric dose tier."
        )
    
    elif age <= 64:
        age_query = (
            "Standard adult dosing guidance for patients "
            "aged 12 to 64 years."
        )
    
    else:
        age_query = (
            "Dosing guidance for patients aged 65 and older "
            "and secondary review for pre-existing conditions."
        )
    
    # Targeted RAG queries
    queries = [
        age_query,
        (
            "Inflammatory biomarker levels, normal reference range, "
            "and dose adjustment guidance. "
            f"Patient biomarker value: {biomarker}."
        ),
        
        (
            "General vaccine dosing ranges and high-dose review "
            f"thresholds. Candidate dose: {dose} micrograms."
        ),
        
        (
            "Prior reaction history and precautions requiring "
            "secondary clinical review. "
            f"Patient prior reaction history: {prior_reaction}."
        ),
        
        (
            "Precautions and secondary review requirements "
            f"for patients with {conditions} pre-existing conditions."
        )
    ]
    
    all_documents = []
    
    total_latency = 0.0
    
    seen_content = set()
    
    # Retrieve documents for each query
    for question in queries:
        documents, latency = query_guidelines(
            question,
            vector_store=vector_store,
            top_k=3
        )
        
        total_latency += latency
        
        for document in documents:
            content = document.page_content.strip()
            
            if content and content not in seen_content:
                seen_content.add(content)
                all_documents.append(document)
    
    references = [
        document.page_content
        for document in all_documents
    ]
    
    return references, total_latency

# GENERATE STRUCTURED REPORT USING GEMINI
def generate_report(
    patient,
    prediction,
    confidence,
    risk_level,
    references
):
    """Generate a structured educational safety report."""
    
    api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. "
            "Add it to your local .env file."
        )
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0
    )
    
    structured_llm = llm.with_structured_output(
        PatientSafetyReport,
        method="json_schema"
    )
    
    patient_id = str(patient["Patient_ID"])
    
    patient_details = {
        "Patient ID": patient_id,
        
        "Age": int(patient["Age"]),
        
        "Biomarker Level": float(
            patient["Biomarker_Level"]
        ),
        
        "Pre-existing Conditions": int(
            patient["Pre_Existing_Conditions"]
        ),
        
        "Vaccine Dose (mcg)": float(
            patient["Vaccine_Dose_mcg"]
        ),
        
        "Prior Reaction History": str(
            patient["Prior_Reaction_History"]
        )
    }
    
    prompt = f"""
You are generating an educational patient safety report
for the mRNA-VIP student engineering prototype.

PATIENT DETAILS:

{json.dumps(patient_details, indent=2)}

MACHINE LEARNING MODEL OUTPUT:

Predicted reaction class: {prediction}

Risk category: {risk_level}

Model confidence: {confidence:.4f}

RETRIEVED GUIDELINE PASSAGES:

{json.dumps(references, indent=2)}

STRICT SAFETY INSTRUCTIONS:

1. Summarize patient information accurately.

2. Explain the ML prediction without presenting it
    as a medical diagnosis.

3. Use only the supplied retrieved passages for
    guideline references.

4. Never invent clinical metrics, normal ranges,
    statistics, dosage instructions, or medical guidelines.

5. Do not assume that a biomarker is elevated unless
    the supplied source establishes its normal reference range.

6. Compare the candidate dose with the source's stated
    general dosing range without treating it as a prescription.

7. Mention age-related guidance only when supported
    by the retrieved passages.

8. Mention prior-reaction precautions only when supported
    by the retrieved passages.

9. If information is insufficient, explicitly state that
    the source does not provide enough information.

10. Do not recommend a specific dose or make treatment decisions.

11. Do not claim that the ML prediction is a clinical diagnosis.

12. Include a clear educational-use disclaimer.

13. This reference document is educational project material,
    not official Moderna clinical or regulatory guidance.

14. Do not convert the model's predicted class into a
    clinical risk assessment.

Return a concise and understandable structured report.
"""
    # Generate and validate structured output.
    # Retry once if generation or validation fails.
    
    for attempt in range(2):
        try:
            report = structured_llm.invoke(prompt)
            
            # Preserve actual ML model prediction
            report.risk_assessment = PatientRiskAssessment(
                risk_prediction=prediction,
                risk_level=risk_level,
                confidence=round(confidence, 4)
            )
            
            report.patient_id = patient_id
            
            return report
        
        except Exception as error:
            if attempt == 1:
                raise RuntimeError(
                    f"Report generation failed after retry: {error}"
                ) from error
            
            prompt += """

Please regenerate the report.
Ensure that the output follows the supplied Pydantic schema
and all safety instructions exactly.
"""

# SAVE JSON AND MARKDOWN REPORTS
def save_report(report):
    """Save structured report in JSON and Markdown formats."""
    
    json_path = REPORT_DIR / "patient_safety_report.json"
    
    markdown_path = REPORT_DIR / "patient_safety_report.md"
    
    # Save JSON
    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(
            report.model_dump_json(indent=4)
        )
    
    # Create Markdown report
    markdown = f"""
# mRNA-VIP - Patient Safety Report

## Patient Information
- Patient ID: {report.patient_id}

## Risk Assessment
- Predicted Reaction Class: {report.risk_assessment.risk_prediction}
- Risk Category: {report.risk_assessment.risk_level}
- Model Confidence: {report.risk_assessment.confidence:.2%}

## Patient Summary
{report.patient_summary}

## Safety Observations
"""
    for item in report.safety_observations:
        markdown += f"\n- {item}"
    
    markdown += "\n\n## Retrieved Guideline References\n"
    
    for reference in report.guideline_references:
        markdown += f"\n- {reference.content}\n"
    
    markdown += "\n## Recommendations\n"
    
    for item in report.recommendations:
        markdown += f"\n- {item}"
    
    markdown += """

## Disclaimer
This report is generated by the mRNA-VIP student engineering
prototype for educational purposes only.

The reference document is not official Moderna clinical or
regulatory guidance.

This report is not a medical diagnosis or a substitute for
professional clinical assessment. It must not be used to make
real-world vaccination or treatment decisions.
"""
    # Save Markdown
    with open(
        markdown_path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(markdown)
    print("\nReports saved successfully.")
    print("JSON:", json_path)
    print("Markdown:", markdown_path)

def main():
    print("Loading patient dataset...")
    
    df = load_patient_data()
    
    print("Loading trained risk model...")
    
    model = joblib.load(MODEL_PATH)
    
    # Select one sample patient
    patient = df.iloc[0].to_dict()
    
    print("\nSelected Patient:", patient["Patient_ID"])
    
    # Predict patient risk
    print("\nPredicting patient reaction risk...")
    
    prediction, confidence, risk_level = predict_patient_risk(
        patient,
        model
    )
    
    print("Predicted class:", prediction)
    
    print("Risk category:", risk_level)
    
    print("Confidence:", round(confidence, 4))
    
    # Retrieve guidelines
    print("\nRetrieving safety guidelines...")
    
    references, latency = retrieve_guidelines(patient)
    rag_latency = latency
    
    print("Retrieved guideline passages:", len(references))
    
    print(
        "Total retrieval latency:",
        round(latency, 4),
        "seconds"
    )
    
    if not references:
        raise RuntimeError(
            "No guideline passages retrieved. "
            "Check the RAG database."
        )
    
    # Generate report
    print("\nGenerating structured safety report...")
    
    llm_start = time.perf_counter()
    report = generate_report(
        patient,
        prediction,
        confidence,
        risk_level,
        references
    )
    
    llm_latency = time.perf_counter() - llm_start
    
    # Save reports
    save_report(report)
    metrics = {
        "rag_retrieval_seconds": round(rag_latency, 4),
        "llm_generation_seconds": round(llm_latency, 4)
    }
    
    metrics_path = REPORT_DIR / "report_generation_metrics.json"
    
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    
    print("Latency metrics saved:", metrics_path)
    
    print("\nPatient safety report generation completed.")

if __name__ == "__main__":
    main()
