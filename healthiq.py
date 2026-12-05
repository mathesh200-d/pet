
import re
import pandas as pd
from pathlib import Path
from datetime import date


# ==========================================
# PET HEALTHIQ - CORE PROCESSING ENGINE
# ==========================================

DATA_DIR = Path("data")


def load_datasets():
    """Load all eight HealthIQ CSV datasets."""

    filenames = {
        "pets": "pets.csv",
        "consultations": "consultations.csv",
        "medications": "medications.csv",
        "vaccinations": "vaccinations.csv",
        "observations": "observations.csv",
        "medical_alerts": "medical_alerts.csv",
        "medication_results": "medication_results.csv",
        "vaccination_results": "vaccination_results.csv",
    }

    datasets = {}

    for key, filename in filenames.items():
        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing dataset: {path}")

        datasets[key] = pd.read_csv(path)

    return datasets


# ==========================================
# 1. COMPLAINT CLASSIFICATION
# ==========================================

COMPLAINT_RULES = {
    "skin": [
        "itching", "itch", "redness", "rash", "skin",
        "hair loss", "dermatitis", "scratching", "lesion"
    ],
    "digestive": [
        "vomiting", "diarrhea", "diarrhoea", "stomach",
        "appetite", "constipation", "digestive"
    ],
    "respiratory": [
        "cough", "sneezing", "breathing", "respiratory",
        "nasal discharge"
    ],
    "mobility": [
        "limping", "joint pain", "walking", "lameness",
        "mobility", "swelling"
    ],
    "general": [
        "fever", "weakness", "lethargy", "fatigue",
        "infection", "pain"
    ]
}


def classify_complaint(complaint):
    """Keyword-based complaint categorization baseline."""

    if pd.isna(complaint):
        return "unknown"

    text = str(complaint).lower()

    for category, keywords in COMPLAINT_RULES.items():
        for keyword in keywords:
            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, text):
                return category

    return "unknown"


def classify_all_complaints(consultations):
    result = consultations.copy()

    result["complaint_category"] = result["complaint"].apply(
        classify_complaint
    )

    return result


# ==========================================
# 2. RECURRING MEDICAL PATTERN DETECTION
# ==========================================

def detect_medical_patterns(
    consultations,
    min_visits=3,
    window_days=365
):
    """
    Identify repeated complaint categories for the same pet
    within a rolling time window.

    These are historical patterns, not diagnoses.
    """

    df = consultations.copy()

    df["visit_date"] = pd.to_datetime(
        df["visit_date"], errors="coerce"
    )

    if "complaint_category" not in df.columns:
        df["complaint_category"] = df["complaint"].apply(
            classify_complaint
        )

    df = df.dropna(subset=["visit_date"])

    alerts = []

    for (pet_id, category), group in df.groupby(
        ["pet_id", "complaint_category"]
    ):

        if category == "unknown":
            continue

        group = group.sort_values("visit_date").reset_index(drop=True)

        dates = group["visit_date"]

        for end_index in range(len(group)):
            end_date = dates.iloc[end_index]
            start_date = end_date - pd.Timedelta(days=window_days)

            matching = group[
                (group["visit_date"] >= start_date) &
                (group["visit_date"] <= end_date)
            ]

            if len(matching) >= min_visits:

                record_ids = matching["record_id"].astype(str).tolist()

                alerts.append({
                    "pet_id": pet_id,
                    "category": category,
                    "visit_count": len(matching),
                    "period_start": matching["visit_date"].min().date(),
                    "period_end": matching["visit_date"].max().date(),
                    "record_ids": ", ".join(record_ids),
                    "complaints": " | ".join(
                        matching["complaint"].fillna("").astype(str)
                    ),
                    "alert": (
                        f"{len(matching)} recorded {category} complaints "
                        f"within {window_days} days. "
                        "Consider discussing this history with a veterinarian."
                    )
                })

                break

    return pd.DataFrame(alerts)


# ==========================================
# 3. VACCINATION REMINDER ENGINE
# ==========================================

def vaccination_reminder_engine(vaccinations, today=None):

    df = vaccinations.copy()

    today = pd.Timestamp(today or date.today())
    today = today.normalize()

    df["next_due_date"] = pd.to_datetime(
        df["next_due_date"], errors="coerce"
    )

    df["days_remaining"] = (
        df["next_due_date"] - today
    ).dt.days

    def get_status(days):
        if pd.isna(days):
            return "Date unavailable"

        if days < 0:
            return "Overdue - verify with veterinarian"

        if days <= 7:
            return "Due within 7 days"

        if days <= 30:
            return "Upcoming within 30 days"

        return "Scheduled"

    df["reminder_status"] = df["days_remaining"].apply(get_status)

    return df


# ==========================================
# 4. MEDICATION REMINDER ENGINE
# ==========================================

def medication_reminder_engine(medications, today=None):

    df = medications.copy()

    today = pd.Timestamp(today or date.today())
    today = today.normalize()

    df["end_date"] = pd.to_datetime(
        df["end_date"], errors="coerce"
    )

    df["days_remaining"] = (
        df["end_date"] - today
    ).dt.days

    def get_status(days):
        if pd.isna(days):
            return "End date unavailable"

        if days < 0:
            return "Recorded end date passed - verify with owner"

        if days <= 3:
            return "Recorded end date approaching"

        return "Recorded course in progress"

    df["reminder_status"] = df["days_remaining"].apply(get_status)

    return df


# ==========================================
# 5. PET MEDICAL HISTORY REPORT
# ==========================================

def generate_pet_health_summary(pet_id, datasets):

    pets = datasets["pets"]
    consultations = datasets["consultations"]
    medications = datasets["medications"]
    vaccinations = datasets["vaccinations"]
    observations = datasets["observations"]
    alerts = datasets["medical_alerts"]

    pet_data = pets[pets["pet_id"] == pet_id]

    if pet_data.empty:
        return f"No pet found with ID: {pet_id}"

    pet = pet_data.iloc[0]

    report = []

    report.append("=" * 55)
    report.append("             PET HEALTHIQ")
    report.append("          PET MEDICAL HISTORY")
    report.append("=" * 55)

    report.append("\nPET PROFILE")
    report.append("-" * 40)
    report.append(f"Pet ID: {pet['pet_id']}")
    report.append(f"Name: {pet['pet_name']}")
    report.append(f"Species: {pet['species']}")
    report.append(f"Breed: {pet['breed']}")
    report.append(f"Date of Birth: {pet['date_of_birth']}")
    report.append(f"Sex: {pet['sex']}")
    report.append(f"Recorded Weight: {pet['weight_kg']} kg")

    # Consultation history
    pet_consultations = consultations[
        consultations["pet_id"] == pet_id
    ].copy()

    report.append("\nCONSULTATION HISTORY")
    report.append("-" * 40)

    if pet_consultations.empty:
        report.append("No consultation records found.")
    else:
        for _, row in pet_consultations.iterrows():
            report.append(
                f"\nDate: {row['visit_date']}"
                f"\nComplaint: {row['complaint']}"
                f"\nRecorded Diagnosis: {row['diagnosis']}"
                f"\nVerification: {row['verification_status']}"
            )

    # Medication history
    pet_medications = medications[
        medications["pet_id"] == pet_id
    ]

    report.append("\nMEDICATION HISTORY")
    report.append("-" * 40)

    if pet_medications.empty:
        report.append("No medication records found.")
    else:
        for _, row in pet_medications.iterrows():
            report.append(
                f"\nMedicine: {row['medicine']}"
                f"\nInstructions: {row['instructions']}"
                f"\nStart: {row['start_date']}"
                f"\nEnd: {row['end_date']}"
                f"\nVerification: {row['verification_status']}"
            )

    # Vaccination history
    pet_vaccinations = vaccinations[
        vaccinations["pet_id"] == pet_id
    ]

    report.append("\nVACCINATION HISTORY")
    report.append("-" * 40)

    if pet_vaccinations.empty:
        report.append("No vaccination records found.")
    else:
        for _, row in pet_vaccinations.iterrows():
            report.append(
                f"\nVaccine: {row['vaccine']}"
                f"\nAdministered: {row['administered_date']}"
                f"\nNext Due: {row['next_due_date']}"
                f"\nVerification: {row['verification_status']}"
            )

    # Observations
    pet_observations = observations[
        observations["pet_id"] == pet_id
    ]

    report.append("\nOBSERVATIONS")
    report.append("-" * 40)

    for _, row in pet_observations.iterrows():
        report.append(
            f"\nDate: {row['date']}"
            f"\nWeight: {row['weight_kg']} kg"
            f"\nAppetite: {row['appetite']}"
            f"\nSymptoms: {row['symptoms']}"
        )

    # Pattern alerts
    pet_alerts = alerts[
        alerts["pet_id"] == pet_id
    ]

    report.append("\nRECURRING PATTERN OBSERVATIONS")
    report.append("-" * 40)

    if pet_alerts.empty:
        report.append("No recurring patterns identified.")
    else:
        for _, row in pet_alerts.iterrows():
            report.append(
                f"\nCategory: {row['category']}"
                f"\nRecorded Visits: {row['visit_count']}"
                f"\nObservation: {row['alert']}"
            )

    report.append("\n" + "=" * 55)
    report.append(
        "IMPORTANT: This report summarizes recorded information. "
        "It does not provide a diagnosis or treatment recommendation."
    )
    report.append(
        "OCR-extracted information must be reviewed before being "
        "accepted as a verified medical record."
    )
    report.append("=" * 55)

    return "\n".join(report)
