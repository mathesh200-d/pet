
import streamlit as st
import easyocr
import pandas as pd
import numpy as np
import re
from PIL import Image
from io import BytesIO
from datetime import datetime
from pathlib import Path

from healthiq import detect_medical_patterns

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    KeepTogether, PageBreak
)

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Pet HealthIQ",
    page_icon="🐶",
    layout="wide"
)

st.title("🐶 Pet HealthIQ")
st.caption("AI-assisted veterinary medical record extraction")
st.markdown("---")


# ==================================================
# HEALTH INTELLIGENCE DASHBOARD
# ==================================================

DATA_DIR = Path("data")


@st.cache_data
def load_dashboard_data():
    """Load the five core historical demo datasets."""
    required = {
        "pets": "pets.csv",
        "consultations": "consultations.csv",
        "observations": "observations.csv",
        "medications": "medications.csv",
        "vaccinations": "vaccinations.csv",
    }

    datasets = {}
    missing = []

    for key, filename in required.items():
        path = DATA_DIR / filename
        if not path.exists():
            missing.append(str(path))
        else:
            datasets[key] = pd.read_csv(path)

    if missing:
        raise FileNotFoundError(
            "Missing required data files: " + ", ".join(missing)
        )

    return datasets


def add_season_columns(consultations):
    """Assign Indian seasonal groups to consultation dates."""
    df = consultations.copy()
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df = df.dropna(subset=["visit_date"])

    def season_for_month(month):
        if month in [12, 1, 2]:
            return "Winter"
        if month in [3, 4, 5]:
            return "Summer"
        if month in [6, 7, 8, 9]:
            return "Monsoon"
        return "Post-Monsoon"

    df["season"] = df["visit_date"].dt.month.apply(season_for_month)
    df["year"] = df["visit_date"].dt.year

    if "complaint_category" not in df.columns:
        df["complaint_category"] = "Unclassified"

    df["complaint_category"] = (
        df["complaint_category"].fillna("Unclassified").astype(str)
    )

    # This dashboard uses synthetic rows only, matching the demo engine.
    if "verification_status" in df.columns:
        df = df[
            df["verification_status"].astype(str).str.lower() == "synthetic"
        ]

    return df


def build_seasonal_tables(consultations):
    df = add_season_columns(consultations)

    if df.empty:
        return df, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    season_order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
    total_records = len(df)
    overall_rates = df["complaint_category"].value_counts(normalize=True)

    summary_rows = []
    for season in season_order:
        season_df = df[df["season"] == season]
        if season_df.empty:
            continue

        counts = season_df["complaint_category"].value_counts()
        for category, count in counts.items():
            season_rate = count / len(season_df)
            overall_rate = float(overall_rates.get(category, 0))
            lift = season_rate / overall_rate if overall_rate else np.nan

            summary_rows.append({
                "season": season,
                "category": category,
                "consultation_count": int(count),
                "unique_dogs": int(season_df.loc[
                    season_df["complaint_category"] == category, "pet_id"
                ].nunique()),
                "season_total": int(len(season_df)),
                "season_rate_percent": round(season_rate * 100, 2),
                "overall_rate_percent": round(overall_rate * 100, 2),
                "seasonal_lift": round(lift, 2) if pd.notna(lift) else np.nan,
            })

    summary = pd.DataFrame(summary_rows)

    yearly_rows = []
    for (year, season, category), group in df.groupby(
        ["year", "season", "complaint_category"]
    ):
        season_total = len(df[(df["year"] == year) & (df["season"] == season)])
        yearly_rows.append({
            "year": int(year),
            "season": season,
            "category": category,
            "consultation_count": int(len(group)),
            "season_total": int(season_total),
            "season_rate_percent": round(len(group) / season_total * 100, 2)
            if season_total else 0,
        })

    yearly = pd.DataFrame(yearly_rows)

    signal_rows = []
    if not summary.empty:
        for category, category_rows in summary.groupby("category"):
            candidates = category_rows[
                (category_rows["season_total"] >= 20)
                & (category_rows["consultation_count"] >= 5)
                & (category_rows["seasonal_lift"] >= 1.25)
            ].sort_values("seasonal_lift", ascending=False)

            if candidates.empty:
                continue

            best = candidates.iloc[0]
            yearly_category = yearly[yearly["category"] == category]
            leading_years = 0

            for year in sorted(yearly_category["year"].unique()):
                year_rows = yearly_category[yearly_category["year"] == year]
                if not year_rows.empty:
                    top_season = year_rows.sort_values(
                        "season_rate_percent", ascending=False
                    ).iloc[0]["season"]
                    if top_season == best["season"]:
                        leading_years += 1

            signal_rows.append({
                "category": category,
                "highest_season": best["season"],
                "season_rate_percent": best["season_rate_percent"],
                "overall_rate_percent": best["overall_rate_percent"],
                "seasonal_lift": best["seasonal_lift"],
                "consultation_records": best["consultation_count"],
                "unique_dogs": best["unique_dogs"],
                "years_with_same_leading_season": leading_years,
                "interpretation": (
                    "Observed seasonal association in synthetic demo data; "
                    "not evidence of causation."
                ),
            })

    signals = pd.DataFrame(signal_rows)
    return df, summary, yearly, signals


def render_health_dashboard():
    st.header("📊 Health Intelligence Dashboard")
    st.caption(
        "Population-level and individual historical views. "
        "Synthetic demo records are clearly identified."
    )

    try:
        data = load_dashboard_data()
    except Exception as error:
        st.error(f"Dashboard data could not be loaded: {error}")
        st.info(
            "Place pets.csv, consultations.csv, observations.csv, "
            "medications.csv and vaccinations.csv inside the project's data folder."
        )
        return

    pets = data["pets"]
    consultations = data["consultations"].copy()
    observations = data["observations"].copy()
    medications = data["medications"].copy()
    vaccinations = data["vaccinations"].copy()

    consultations["visit_date"] = pd.to_datetime(
        consultations["visit_date"], errors="coerce"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dogs", f"{pets['pet_id'].nunique():,}")
    c2.metric("Consultations", f"{len(consultations):,}")
    c3.metric("Observations", f"{len(observations):,}")
    c4.metric("Medication records", f"{len(medications):,}")

    if not consultations["visit_date"].dropna().empty:
        start_date = consultations["visit_date"].min().strftime("%d %b %Y")
        end_date = consultations["visit_date"].max().strftime("%d %b %Y")
        st.caption(f"Consultation history: {start_date} – {end_date}")

    st.warning(
        "DEMO DATA: These records are synthetic. Patterns shown here test "
        "software behaviour and are not clinical evidence or veterinary advice."
    )

    st.subheader("1. Seasonal Intelligence")

    seasonal_df, seasonal_summary, yearly_trends, seasonal_signals = (
        build_seasonal_tables(consultations)
    )

    if seasonal_summary.empty:
        st.info("No seasonal data is available.")
    else:
        season_counts = (
            seasonal_df.groupby("season").size()
            .reindex(["Winter", "Summer", "Monsoon", "Post-Monsoon"])
            .dropna()
        )
        st.bar_chart(season_counts)

        if seasonal_signals.empty:
            st.info("No seasonal signals met the current demo thresholds.")
        else:
            st.write("**Possible seasonal associations detected**")
            display_signals = seasonal_signals.rename(columns={
                "category": "Complaint category",
                "highest_season": "Highest season",
                "season_rate_percent": "Season rate (%)",
                "overall_rate_percent": "Overall rate (%)",
                "seasonal_lift": "Seasonal lift",
                "consultation_records": "Consultation records",
                "unique_dogs": "Unique dogs",
                "years_with_same_leading_season": "Years with same leading season",
            })
            st.dataframe(display_signals, use_container_width=True, hide_index=True)

        with st.expander("View seasonal breakdown"):
            st.dataframe(
                seasonal_summary.sort_values(
                    ["category", "season"]
                ),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("View year-by-year seasonal trends"):
            st.dataframe(
                yearly_trends.sort_values(["year", "category", "season"]),
                use_container_width=True,
                hide_index=True,
            )

    st.caption(
        "Seasonal lift compares a category's rate within a season with its "
        "overall rate across the available synthetic consultation records. "
        "It does not establish causation. Incomplete seasons may affect comparisons."
    )

    st.markdown("---")
    st.subheader("2. Individual Pet Health Timeline")

    pet_options = pets[["pet_id", "pet_name"]].drop_duplicates().copy()
    pet_options["display"] = (
        pet_options["pet_name"].astype(str)
        + " ("
        + pet_options["pet_id"].astype(str)
        + ")"
    )
    selected_display = st.selectbox(
        "Select a dog",
        pet_options["display"].tolist(),
        key="dashboard_pet_select",
    )
    selected_pet_id = pet_options.loc[
        pet_options["display"] == selected_display, "pet_id"
    ].iloc[0]

    pet_row = pets[pets["pet_id"] == selected_pet_id].iloc[0]
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Pet", str(pet_row["pet_name"]))
    p2.metric("Breed", str(pet_row["breed"]))
    p3.metric("Recorded weight", f"{pet_row['weight_kg']} kg")
    p4.metric("Pet ID", str(selected_pet_id))

    pet_visits = consultations[
        consultations["pet_id"] == selected_pet_id
    ].sort_values("visit_date", ascending=False)

    pet_observations = observations[
        observations["pet_id"] == selected_pet_id
    ].copy()
    pet_observations["date"] = pd.to_datetime(
        pet_observations["date"], errors="coerce"
    )
    pet_observations = pet_observations.sort_values("date")

    pet_medications = medications[
        medications["pet_id"] == selected_pet_id
    ].copy()
    pet_vaccinations = vaccinations[
        vaccinations["pet_id"] == selected_pet_id
    ].copy()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Consultations", "Weight & observations", "Medications", "Vaccinations"
    ])

    with tab1:
        st.write(f"**Recorded consultations: {len(pet_visits)}**")
        if pet_visits.empty:
            st.info("No consultation records found for this dog.")
        else:
            st.dataframe(
                pet_visits[[
                    "visit_date", "complaint", "diagnosis",
                    "complaint_category", "verification_status"
                ]],
                use_container_width=True,
                hide_index=True,
            )

    with tab2:
        if pet_observations.empty:
            st.info("No observation records found.")
        else:
            weight_data = pet_observations.dropna(
                subset=["weight_kg"]
            ).set_index("date")[["weight_kg"]]
            if not weight_data.empty:
                st.line_chart(weight_data)
            st.dataframe(
                pet_observations,
                use_container_width=True,
                hide_index=True,
            )

    with tab3:
        if pet_medications.empty:
            st.info("No medication records found.")
        else:
            st.dataframe(
                pet_medications,
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Medication entries are historical placeholders in this "
                "synthetic dataset. A recorded end date does not confirm that "
                "a medicine was taken or that a course was completed."
            )

    with tab4:
        if pet_vaccinations.empty:
            st.info("No vaccination records found.")
        else:
            st.dataframe(
                pet_vaccinations,
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Dates are synthetic placeholders. Use only due dates "
                "confirmed by the veterinary team for real reminders."
            )

    st.markdown("---")
    st.subheader("3. Repeated Historical Complaint Categories")

    try:
        patterns = detect_medical_patterns(
            consultations,
            min_visits=3,
            window_days=365,
        )
        if patterns.empty:
            st.info("No repeated categories met the current threshold.")
        else:
            st.dataframe(patterns, use_container_width=True, hide_index=True)
        st.caption(
            "These are repeated recorded complaint categories within a "
            "365-day window, not diagnoses. Routine and preventive visits "
            "may appear as repeated visit categories."
        )
    except Exception as error:
        st.error(f"Pattern analysis could not be completed: {error}")

    st.caption(
        "Pet HealthIQ | Synthetic demonstration dashboard | "
        "Veterinary verification required"
    )


render_health_dashboard()
st.markdown("---")

# ==================================================
# OCR ENGINE
# ==================================================

@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"], gpu=False)


# ==================================================
# TEXT EXTRACTION HELPERS
# ==================================================

def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def extract_section(text, start_labels, end_labels):
    """Extract text between two document section labels."""

    start_match = None

    for label in start_labels:
        match = re.search(label, text, re.I)
        if match:
            start_match = match
            break

    if not start_match:
        return ""

    remaining = text[start_match.end():]
    positions = []

    for label in end_labels:
        match = re.search(label, remaining, re.I)
        if match:
            positions.append(match.start())

    if not positions:
        return ""

    return remaining[:min(positions)].strip(" :-_.,\n")


def extract_fields(text):
    """Extract labelled fields while preserving complete section text."""
    raw = str(text or "").replace("\r", "\n")
    # Keep line breaks for table/label separation; normalize whitespace within lines.
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    lines = [line for line in lines if line]
    joined = "\n".join(lines)

    def value_after_label(label_patterns, stop_patterns=()):
        labels = "|".join(f"(?:{p})" for p in label_patterns)
        stops = "|".join(f"(?:{p})" for p in stop_patterns)
        pattern = rf"(?ims)^\s*(?:{labels})\s*[:\-]?\s*(.*?)(?=^\s*(?:{stops})\b|\Z)" if stops else rf"(?ims)^\s*(?:{labels})\s*[:\-]?\s*(.*)$"
        match = re.search(pattern, joined)
        if not match:
            return ""
        value = re.sub(r"\s+", " ", match.group(1)).strip(" :-_.,\n")
        return value

    pet_name = value_after_label([r"Pet\s*Name"], [r"Species", r"Breed", r"Weight", r"Visit\s*Date", r"Owner\s*/\s*Record\s*ID"])
    species = value_after_label([r"Species"], [r"Breed", r"Weight", r"Visit\s*Date", r"Owner\s*/\s*Record\s*ID"])
    breed = value_after_label([r"Breed"], [r"Weight", r"Visit\s*Date", r"Owner\s*/\s*Record\s*ID", r"2\.\s*Consultation"])

    def section(label, stops):
        return value_after_label([label], stops)

    weight_match = re.search(r"(?i)\bWeight\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?\s*kg)\b", joined)
    date_match = re.search(r"(?i)\bVisit\s*Date\s*[:\-]?\s*(\d{1,2}[\s./-]+\d{1,2}[\s./-]+\d{4})", joined)

    complaint = section(r"Presenting\s*Complaint(?:\s*/\s*Symptoms)?", [r"Clinical\s*Findings", r"Diagnosis", r"3\.\s*Medication", r"4\.\s*Verification"])
    findings = section(r"Clinical\s*Findings", [r"Diagnosis", r"Additional\s*Advice", r"Follow[\s-]*up", r"3\.\s*Medication", r"4\.\s*Verification"])
    diagnosis = section(r"Diagnosis", [r"Additional\s*Advice", r"Follow[\s-]*up", r"3\.\s*Medication", r"4\.\s*Verification"])
    advice = section(r"Additional\s*Advice", [r"Follow[\s-]*up", r"3\.\s*Medication", r"4\.\s*Verification"])
    followup = section(r"Follow[\s-]*up", [r"3\.\s*Medication", r"4\.\s*Verification", r"Source\s*page"])

    return {
        "Pet Name": pet_name,
        "Species": species,
        "Breed": breed,
        "Weight": weight_match.group(1) if weight_match else "",
        "Visit Date": date_match.group(1) if date_match else "",
        "Presenting Complaint": complaint,
        "Clinical Findings": findings,
        "Recorded Diagnosis": diagnosis,
        "Additional Advice": advice,
        "Follow-up": followup,
    }


def extract_medications_from_native_text(text):
    """Read a simple three-column medication table from embedded PDF text.

    The parser only accepts rows after the medication table header and before
    the verification section. It rejects explicit no-medication placeholders.
    """
    columns = ["Medicine / Treatment", "Dosage / Instructions", "Duration"]
    empty = pd.DataFrame(columns=columns)
    lines = [re.sub(r"\s+", " ", line).strip() for line in str(text or "").splitlines()]
    lines = [line for line in lines if line]
    header_end = None
    for i in range(max(0, len(lines) - 2)):
        if (re.fullmatch(r"Medication\s*/\s*Treatment", lines[i], re.I) and
            re.fullmatch(r"Dosage\s*/\s*Instructions", lines[i + 1], re.I) and
            re.fullmatch(r"Duration", lines[i + 2], re.I)):
            header_end = i + 3
            break
    if header_end is None:
        return empty

    try:
        end = next(i for i in range(header_end, len(lines)) if re.search(r"4\.\s*Verification|^Verification$", lines[i], re.I))
    except StopIteration:
        end = len(lines)
    body = lines[header_end:end]
    rows = []
    # The sample table's embedded text is emitted in row-major cell order.
    # Preserve each complete cell exactly; don't use unrelated OCR coordinates.
    idx = 0
    while idx + 2 < len(body):
        medicine, dosage, duration = (body[idx].strip(), body[idx + 1].strip(), body[idx + 2].strip())
        idx += 3
        if re.fullmatch(r"No medication entered", medicine, re.I):
            continue
        if re.fullmatch(r"(?:No rows extracted|No medication|No treatment entered)", medicine, re.I):
            continue
        # Reject short OCR fragments while retaining actual descriptive medicine names.
        if len(medicine) < 4 or len(re.findall(r"[A-Za-z]", medicine)) < 3:
            continue
        if re.fullmatch(r"(?i)(them|the|and|or|not specified|not provided|no dosage entered)", medicine):
            continue
        rows.append({columns[0]: medicine, columns[1]: dosage, columns[2]: duration})
    return pd.DataFrame(rows, columns=columns) if rows else empty


# ==================================================
# MEDICATION CANDIDATES FROM OCR POSITIONS
# ==================================================

def extract_medication_candidates(results, image_width, image_height):
    """Extract only rows below a medication-table header on this page.

    Uses OCR bounding boxes and stops at the next section heading. It deliberately
    returns candidates for human review rather than inferring missing values.
    """
    empty = pd.DataFrame(columns=[
        "Medicine / Treatment", "Dosage / Instructions", "Duration"
    ])
    if not results:
        return empty

    tokens = []
    for bbox, text, confidence in results:
        xs = [point[0] for point in bbox]
        ys = [point[1] for point in bbox]
        tokens.append({
            "x": sum(xs) / len(xs) / image_width,
            "y": sum(ys) / len(ys) / image_height,
            "text": str(text).strip(),
            "confidence": float(confidence),
            "height": max(ys) - min(ys),
        })

    # Build visual text lines using a tolerance based on typical OCR box height.
    tokens.sort(key=lambda item: item["y"])
    median_h = float(np.median([t["height"] for t in tokens])) / image_height
    tolerance = max(0.009, min(0.022, median_h * 0.65))
    lines = []
    for token in tokens:
        if not lines or abs(token["y"] - lines[-1]["y"]) > tolerance:
            lines.append({"y": token["y"], "tokens": [token]})
        else:
            line = lines[-1]
            line["tokens"].append(token)
            line["y"] = sum(t["y"] for t in line["tokens"]) / len(line["tokens"])
    for line in lines:
        line["tokens"].sort(key=lambda item: item["x"])
        line["text"] = " ".join(t["text"] for t in line["tokens"])
        line["norm"] = re.sub(r"[^a-z ]", " ", line["text"].lower())

    header_idx = None
    for idx, line in enumerate(lines):
        norm = line["norm"]
        has_med = "medication" in norm or "medicine" in norm or "treatment" in norm
        has_dose = "dosage" in norm or "instruction" in norm
        has_duration = "duration" in norm or "days" in norm
        if has_med and (has_dose or has_duration):
            header_idx = idx
            break
    if header_idx is None:
        return empty

    header_tokens = lines[header_idx]["tokens"]
    def header_x(patterns, fallback):
        found = [t["x"] for t in header_tokens
                 if any(re.search(pattern, t["text"], re.I) for pattern in patterns)]
        return float(np.mean(found)) if found else fallback

    med_x = header_x([r"medication", r"medicine", r"treatment"], 0.16)
    dose_x = header_x([r"dosage", r"instruction"], 0.57)
    dur_x = header_x([r"duration", r"days"], 0.90)
    # Midpoints between header labels define the table's column boundaries.
    boundary1 = (med_x + dose_x) / 2
    boundary2 = (dose_x + dur_x) / 2

    stop_patterns = [
        r"^additional advice", r"^follow up", r"^followup",
        r"^verification", r"^summary for veterinarian",
        r"^vaccination", r"^signature", r"^veterinary surgeon",
        r"^end of record"
    ]
    extracted = []
    for line in lines[header_idx + 1:]:
        norm = line["norm"].strip()
        if any(re.search(pattern, norm) for pattern in stop_patterns):
            break
        # Ignore blank / page-footer lines and long prose paragraphs.
        if not line["tokens"]:
            continue
        if len(line["text"]) > 180:
            continue
        columns = [[], [], []]
        for token in line["tokens"]:
            x = token["x"]
            col = 0 if x < boundary1 else (1 if x < boundary2 else 2)
            columns[col].append(token["text"])
        values = [" ".join(col).strip(" |:-") for col in columns]
        # Discard repeated headers and lines that clearly belong to another section.
        joined = " ".join(values).lower()
        if ("medication" in joined and "dosage" in joined) or not any(values):
            continue
        if re.search(r"pet information|consultation details|presenting complaint|clinical findings|recorded diagnosis", joined):
            continue
        # Reject pet metadata, diagnoses, OCR placeholders and report boilerplate.
        medicine_text = values[0].strip()
        medicine_norm = re.sub(r"[^a-z0-9 ]", " ", medicine_text.lower())
        reject_starts = (
            "pet name", "species", "breed", "weight", "visit date",
            "owner record", "owner id", "diagnosis", "recorded diagnosis",
            "clinical decisions", "example", "source page", "verification"
        )
        if not medicine_text or medicine_norm.startswith(reject_starts):
            continue
        all_values = " ".join(values).lower()
        if "not extracted" in all_values or "not provided" in all_values:
            continue
        if re.fullmatch(r"[-_ .:;]*", medicine_text):
            continue

        extracted.append({
            "Medicine / Treatment": values[0],
            "Dosage / Instructions": values[1],
            "Duration": values[2]
        })

    return pd.DataFrame(extracted, columns=empty.columns)


# ==================================================
# PDF REPORT
# ==================================================

def create_pdf(details, medication_df, ocr_text):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#176B52"),
        fontSize=20
    )

    section_style = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#176B52"),
        spaceBefore=12,
        spaceAfter=7
    )

    body_style = styles["BodyText"]

    story = []

    story.append(Paragraph("PET HEALTHIQ", title_style))
    story.append(Paragraph(
        "VETERINARY MEDICAL RECORD",
        ParagraphStyle(
            "SubTitle",
            parent=body_style,
            alignment=TA_CENTER
        )
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Generated: " + datetime.now().strftime("%d-%m-%Y %H:%M"),
        body_style
    ))

    story.append(Paragraph("1. Pet Information", section_style))

    pet_rows = [["Field", "Extracted / Verified Value"]]

    for key in ["Pet Name", "Species", "Breed", "Weight", "Visit Date"]:
        pet_rows.append([key, str(details.get(key, "")) or "Not extracted"])

    table = Table(pet_rows, colWidths=[55 * mm, 105 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176B52")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))
    story.append(table)

    story.append(Paragraph("2. Clinical Information", section_style))

    for key in [
        "Presenting Complaint",
        "Clinical Findings",
        "Recorded Diagnosis",
        "Additional Advice",
        "Follow-up"
    ]:
        value = str(details.get(key, "")).strip() or "Not reliably extracted"
        story.append(Paragraph(f"<b>{key}:</b> {value}", body_style))
        story.append(Spacer(1, 5))

    story.append(Paragraph("3. Medication Candidates", section_style))

    medication_rows = [
        ["Medicine / Treatment", "Dosage / Instructions", "Duration"]
    ]

    for _, row in medication_df.iterrows():
        medication_rows.append([
            str(row.get("Medicine / Treatment", "")),
            str(row.get("Dosage / Instructions", "")),
            str(row.get("Duration", ""))
        ])

    if len(medication_rows) == 1:
        medication_rows.append(["No rows extracted", "", ""])

    med_table = Table(
        medication_rows,
        colWidths=[55 * mm, 75 * mm, 30 * mm],
        repeatRows=1
    )

    med_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176B52")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))

    story.append(med_table)

    story.append(Paragraph("4. Verification Notice", section_style))
    story.append(Paragraph(
        "Medication names, dosage, duration, clinical findings and dates "
        "must be checked against the original veterinary prescription. "
        "OCR confidence measures text recognition only, not medical correctness. "
        "This report is not a diagnosis or a treatment recommendation.",
        body_style
    ))

   

    doc.build(story)

    buffer.seek(0)
    return buffer


# ==================================================
# SESSION STATE
# ==================================================

if "visit_records" not in st.session_state:
    st.session_state.visit_records = None
if "visit_pdf" not in st.session_state:
    st.session_state.visit_pdf = None
if "processed_signature" not in st.session_state:
    st.session_state.processed_signature = None


# ==================================================
# MULTI-PAGE VISIT DOCUMENT OCR
# Each PDF page is treated as ONE complete visit.
# ==================================================

def render_pdf_pages(pdf_bytes, dpi=220):
    """Render every PDF page independently using PyMuPDF."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required for PDF uploads. Install it with: "
            "pip install pymupdf"
        ) from exc

    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    rendered = []
    for page_number in range(len(document)):
        page = document.load_page(page_number)
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        rendered.append((page_number + 1, image))
    document.close()
    return rendered


def weight_history_dataframe(visit_records):
    """Return valid dated weights without inventing or interpolating values."""
    rows = []
    for visit in visit_records:
        details = visit.get("details", {})
        raw_weight = str(details.get("Weight", "") or "")
        raw_date = str(details.get("Visit Date", "") or "")
        weight_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg)?", raw_weight, re.I)
        date = pd.to_datetime(raw_date, dayfirst=True, errors="coerce")
        if weight_match and pd.notna(date):
            rows.append({
                "Visit date": date,
                "Weight (kg)": float(weight_match.group(1)),
                "Source page": visit.get("source_page"),
                "Reviewed": bool(visit.get("verified", False)),
            })
    if not rows:
        return pd.DataFrame(columns=["Visit date", "Weight (kg)", "Source page", "Reviewed"])
    return pd.DataFrame(rows).sort_values("Visit date").reset_index(drop=True)


def disease_history_analysis(visit_records):
    """Summarize recorded diagnoses and recurring complaint terms without diagnosing."""
    rows = []
    symptom_terms = [
        "scratching", "itching", "itch", "redness", "vomiting",
        "diarrhea", "diarrhoea", "cough", "sneezing", "limping",
        "lethargy", "fever", "swelling", "hair loss"
    ]

    for visit in visit_records:
        details = visit.get("details", {})
        diagnosis_raw = str(details.get("Recorded Diagnosis", "") or "").strip()
        complaint = str(details.get("Presenting Complaint", "") or "").strip()
        date_raw = str(details.get("Visit Date", "") or "").strip()
        parsed_date = pd.to_datetime(date_raw, dayfirst=True, errors="coerce")

        # Empty / explicit missing values are not diagnoses.
        missing_markers = {"", "not recorded", "not extracted", "not extracted / not provided", "none", "n/a"}
        diagnosis_present = diagnosis_raw.lower().strip(" .:-") not in missing_markers
        diagnosis_clean = diagnosis_raw
        diagnosis_clean = re.sub(r"\([^)]*\)", " ", diagnosis_clean)
        diagnosis_clean = re.sub(r"\b(follow[- ]?up entry|follow[- ]?up)\b", " ", diagnosis_clean, flags=re.I)
        diagnosis_clean = re.sub(r"\b(demonstration|veterinary confirmation required)\b", " ", diagnosis_clean, flags=re.I)
        diagnosis_clean = re.sub(r"\s+", " ", diagnosis_clean).strip(" .,:;-_")
        if diagnosis_clean.lower() in missing_markers:
            diagnosis_present = False

        complaint_lower = complaint.lower()
        matched_symptoms = [term for term in symptom_terms if re.search(r"\b" + re.escape(term) + r"\b", complaint_lower)]

        rows.append({
            "Visit #": visit.get("source_page", ""),
            "Visit date": parsed_date,
            "Recorded diagnosis": diagnosis_raw if diagnosis_present else "Not recorded",
            "Normalized diagnosis": diagnosis_clean if diagnosis_present else "",
            "Complaint / symptoms": complaint if complaint else "Not recorded",
            "Matched symptom terms": matched_symptoms,
            "Reviewed": bool(visit.get("verified", False)),
        })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame(), pd.DataFrame()

    diagnosis_rows = frame[frame["Normalized diagnosis"].astype(str).str.strip() != ""].copy()
    if not diagnosis_rows.empty:
        diagnosis_summary = (
            diagnosis_rows.groupby("Normalized diagnosis", dropna=False)
            .agg(Visit_count=("Visit #", "count"),
                 Source_pages=("Visit #", lambda x: ", ".join(map(str, x))),
                 All_visits_reviewed=("Reviewed", "all"))
            .reset_index()
            .sort_values(["Visit_count", "Normalized diagnosis"], ascending=[False, True])
        )
    else:
        diagnosis_summary = pd.DataFrame(columns=["Normalized diagnosis", "Visit_count", "Source_pages", "All_visits_reviewed"])

    symptom_rows = []
    for _, row in frame.iterrows():
        for term in row["Matched symptom terms"]:
            symptom_rows.append({"Symptom term": term, "Visit #": row["Visit #"], "Visit date": row["Visit date"]})
    if symptom_rows:
        symptom_summary = (pd.DataFrame(symptom_rows)
            .groupby("Symptom term")
            .agg(Visit_count=("Visit #", "nunique"), Source_pages=("Visit #", lambda x: ", ".join(map(str, x))))
            .reset_index()
            .sort_values(["Visit_count", "Symptom term"], ascending=[False, True]))
    else:
        symptom_summary = pd.DataFrame(columns=["Symptom term", "Visit_count", "Source_pages"])

    return frame, diagnosis_summary, symptom_summary


def build_visit_pdf(visit_records):
    """Create one consolidated PDF with one section per verified visit."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=16 * mm, leftMargin=16 * mm,
        topMargin=15 * mm, bottomMargin=15 * mm
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "HealthIQTitle", parent=styles["Title"],
        alignment=TA_CENTER, textColor=colors.HexColor("#176B52"),
        fontSize=18, spaceAfter=4
    )
    section_style = ParagraphStyle(
        "HealthIQSection", parent=styles["Heading2"],
        textColor=colors.HexColor("#176B52"),
        spaceBefore=8, spaceAfter=5
    )
    body_style = ParagraphStyle(
        "HealthIQBody", parent=styles["BodyText"],
        fontSize=8.5, leading=11
    )

    def safe(value):
        from xml.sax.saxutils import escape
        value = str(value).strip() if value is not None else ""
        return escape(value) if value else "Not extracted / not provided"

    story = [
        Paragraph("PET HEALTHIQ", title_style),
        Paragraph("CONSOLIDATED VETERINARY VISIT HISTORY", body_style),
        Spacer(1, 8),
        Paragraph(
            "Generated: " + datetime.now().strftime("%d-%m-%Y %H:%M"),
            body_style
        ),
        Spacer(1, 8),
        Paragraph(
            "OCR-extracted information must be checked against the original "
            "records. This report is a structured summary, not a diagnosis "
            "or treatment recommendation.",
            body_style
        )
    ]

    for index, visit in enumerate(visit_records, start=1):
        if index > 1:
            story.append(PageBreak())
        story.append(Paragraph(
            f"VISIT {index} — Source PDF page {visit.get('source_page', index)}",
            section_style
        ))
        details = visit.get("details", {})
        pet_rows = [["Pet field", "Value"]]
        for key in ["Pet Name", "Species", "Breed", "Weight"]:
            pet_rows.append([safe(key), safe(details.get(key, ""))])
        pet_table = Table(pet_rows, colWidths=[42 * mm, 125 * mm], repeatRows=1)
        pet_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176B52")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(pet_table)
        story.append(Paragraph("Consultation details", section_style))
        story.append(Paragraph(
            f"<b>Visit date:</b> {safe(details.get('Visit Date', ''))}<br/>"
            f"<b>Presenting complaint:</b> {safe(details.get('Presenting Complaint', ''))}<br/>"
            f"<b>Clinical findings:</b> {safe(details.get('Clinical Findings', ''))}<br/>"
            f"<b>Recorded diagnosis:</b> {safe(details.get('Recorded Diagnosis', ''))}<br/>"
            f"<b>Additional advice:</b> {safe(details.get('Additional Advice', ''))}<br/>"
            f"<b>Follow-up:</b> {safe(details.get('Follow-up', ''))}",
            body_style
        ))
        story.append(Paragraph("Medication / treatment candidates", section_style))
        meds = visit.get("medications", pd.DataFrame())
        rows = [["Medicine / treatment", "Dosage / instructions", "Duration"]]
        if isinstance(meds, pd.DataFrame):
            for _, med in meds.iterrows():
                rows.append([
                    Paragraph(safe(med.get("Medicine / Treatment", "")), body_style),
                    Paragraph(safe(med.get("Dosage / Instructions", "")), body_style),
                    Paragraph(safe(med.get("Duration", "")), body_style)
                ])
        if len(rows) == 1:
            rows.append(["No rows extracted", "", ""])
        med_table = Table(rows, colWidths=[48 * mm, 85 * mm, 34 * mm], repeatRows=1)
        med_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176B52")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(med_table)
        story.append(Paragraph(
            f"<b>Source page:</b> {safe(visit.get('source_page'))} | "
            "<b>Verification:</b> Owner review required",
            body_style
        ))

    # Weight trend: include only dates and numeric weights actually present in visits.
    weight_df = weight_history_dataframe(visit_records)
    if not weight_df.empty:
        story.append(Paragraph("WEIGHT HISTORY", section_style))
        story.append(Paragraph(
            "Recorded weights by visit date. This chart does not interpret whether "
            "a change is healthy or clinically significant.", body_style
        ))
        try:
            import matplotlib.pyplot as plt
            chart_buffer = BytesIO()
            fig, ax = plt.subplots(figsize=(7.0, 2.5))
            ax.plot(weight_df["Visit date"], weight_df["Weight (kg)"], marker="o")
            ax.set_ylabel("Weight (kg)")
            ax.set_xlabel("Visit date")
            ax.grid(True, alpha=0.25)
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(chart_buffer, format="png", dpi=160, bbox_inches="tight")
            plt.close(fig)
            chart_buffer.seek(0)
            from reportlab.platypus import Image as ReportLabImage
            story.append(ReportLabImage(chart_buffer, width=165*mm, height=59*mm))
        except Exception:
            weight_rows = [["Visit date", "Weight (kg)", "Source page"]]
            for _, row in weight_df.iterrows():
                weight_rows.append([
                    row["Visit date"].strftime("%d %b %Y"),
                    f'{row["Weight (kg)"]:.1f}', str(row["Source page"])
                ])
            story.append(Table(weight_rows, colWidths=[60*mm, 50*mm, 45*mm]))

    doc.build(story)
    buffer.seek(0)
    return buffer


st.header("1. Upload Veterinary Visit Records")
st.write(
    "Upload a multi-page PDF where **each page represents one complete visit**. "
    "HealthIQ processes each page separately and creates one consultation record per page."
)
st.info(
    "Example: PDF page 1 = Visit 1, PDF page 2 = Visit 2, PDF page 3 = Visit 3. "
    "All pages may contain pet details, symptoms, findings, diagnosis, medication "
    "and follow-up information."
)

uploaded_file = st.file_uploader(
    "Upload a multi-page veterinary PDF or individual visit image(s)",
    type=["pdf", "jpg", "jpeg", "png"],
    accept_multiple_files=False,
    key="visit_document_upload"
)

if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    file_signature = f"{uploaded_file.name}:{len(file_bytes)}"
    if st.session_state.get("processed_signature") != file_signature:
        st.session_state.pop("visit_records", None)

    if st.button("Process every visit page", type="primary"):
        try:
            native_page_texts = {}
            is_pdf = uploaded_file.type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf")
            if is_pdf:
                page_images = render_pdf_pages(file_bytes)
                # Prefer a PDF's embedded text when present; it is usually more
                # accurate than OCR for digitally generated veterinary records.
                try:
                    import fitz
                    pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
                    native_page_texts = {
                        page_no: pdf_doc.load_page(page_no - 1).get_text("text").strip()
                        for page_no in range(1, len(pdf_doc) + 1)
                    }
                    pdf_doc.close()
                except Exception:
                    native_page_texts = {}
            else:
                image = Image.open(BytesIO(file_bytes)).convert("RGB")
                page_images = [(1, image)]

            reader = load_ocr()
            extracted_visits = []

            progress = st.progress(0, text="Preparing pages...")
            for idx, (page_number, page_image) in enumerate(page_images, start=1):
                progress.progress(
                    int((idx - 1) / len(page_images) * 100),
                    text=f"Reading visit page {page_number} of {len(page_images)}..."
                )
                ocr_results = reader.readtext(np.array(page_image))
                ocr_text = "\n".join(item[1] for item in ocr_results)
                native_text = native_page_texts.get(page_number, "")
                page_text = native_text if len(native_text) >= 60 else ocr_text
                page_details = extract_fields(page_text)
                if len(native_text) >= 60:
                    page_meds = extract_medications_from_native_text(native_text)
                else:
                    page_meds = extract_medication_candidates(
                        ocr_results, page_image.width, page_image.height
                    )
                extracted_visits.append({
                    "source_page": page_number,
                    "details": page_details,
                    "medications": page_meds,
                    "ocr_text": page_text,
                    "ocr_results": ocr_results,
                    "text_source": "Embedded PDF text" if len(native_text) >= 60 else "OCR",
                    "average_confidence": (
                        float(np.mean([item[2] for item in ocr_results]))
                        if ocr_results else 0.0
                    ),
                    "verified": False,
                })
            progress.progress(100, text="All pages processed.")
            st.session_state.visit_records = extracted_visits
            st.session_state.processed_signature = file_signature
            st.session_state.visit_pdf = None
            st.success(
                f"Processed {len(extracted_visits)} page(s). "
                "Each page is stored as a separate visit for review."
            )
        except Exception as error:
            st.error(f"Document processing failed: {error}")

# Review each visit independently.
if st.session_state.get("visit_records"):
    visits = st.session_state.visit_records
    st.markdown("---")
    st.header("2. Review each visit separately")
    st.warning(
        "Check every page against the original PDF. OCR can misread names, "
        "dates, medicine names, strengths, dosage and duration. Unclear values "
        "must remain unconfirmed until checked."
    )

    for visit_index, visit in enumerate(visits):
        page_no = visit["source_page"]
        details = visit["details"]
        with st.expander(
            f"Visit {visit_index + 1} — Source PDF page {page_no} "
            f"— {details.get('Visit Date') or 'Date not extracted'}",
            expanded=(visit_index == 0)
        ):
            if visit.get("text_source") == "OCR":
                source_caption = (
                    f"Text source: OCR | Recognition confidence: "
                    f"{visit['average_confidence'] * 100:.1f}% "
                    "(recognition confidence is not medical accuracy)"
                )
            else:
                source_caption = (
                    "Text source: Embedded PDF text | OCR confidence not applicable. "
                    "All fields still require source review."
                )
            st.caption(source_caption)

            field_keys = [
                "Pet Name", "Species", "Breed", "Weight", "Visit Date",
                "Presenting Complaint", "Clinical Findings",
                "Recorded Diagnosis", "Additional Advice", "Follow-up"
            ]
            edited = {}
            col_a, col_b = st.columns(2)
            for field_index, field in enumerate(field_keys):
                target_col = col_a if field_index % 2 == 0 else col_b
                with target_col:
                    current = str(details.get(field, "") or "")
                    if field in [
                        "Presenting Complaint", "Clinical Findings",
                        "Recorded Diagnosis", "Additional Advice", "Follow-up"
                    ]:
                        edited[field] = st.text_area(
                            field, value=current,
                            key=f"visit_{page_no}_{field}",
                            height=90
                        )
                    else:
                        edited[field] = st.text_input(
                            field, value=current,
                            key=f"visit_{page_no}_{field}"
                        )

            st.markdown("**Medication / treatment candidates for this visit**")
            medication_key = f"visit_meds_{page_no}"
            if medication_key not in st.session_state:
                st.session_state[medication_key] = visit["medications"].copy()
            edited_meds = st.data_editor(
                st.session_state[medication_key],
                num_rows="dynamic",
                use_container_width=True,
                key=f"med_editor_{page_no}"
            )

            verified = st.checkbox(
                "I checked this page's extracted details against the original visit record.",
                value=visit.get("verified", False),
                key=f"visit_verified_{page_no}"
            )

            if st.button("Save this visit review", key=f"save_visit_{page_no}"):
                visits[visit_index]["details"] = edited
                visits[visit_index]["medications"] = edited_meds.copy()
                visits[visit_index]["verified"] = verified
                st.session_state.visit_records = visits
                if verified:
                    st.success(f"Visit from source page {page_no} marked as reviewed.")
                else:
                    st.warning("Saved as unverified. Review is still required.")

            with st.expander(f"View raw OCR text — source page {page_no}"):
                st.text(visit["ocr_text"])

    st.markdown("---")
    st.header("3. Consolidated visit history")
    summary_rows = []
    for visit_index, visit in enumerate(st.session_state.visit_records, start=1):
        d = visit["details"]
        summary_rows.append({
            "Visit #": visit_index,
            "Source page": visit["source_page"],
            "Pet": d.get("Pet Name", ""),
            "Visit date": d.get("Visit Date", ""),
            "Recorded diagnosis": d.get("Recorded Diagnosis", ""),
            "Reviewed": "Yes" if visit.get("verified") else "No"
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.subheader("Weight history across visits")
    weight_df = weight_history_dataframe(st.session_state.visit_records)
    if not weight_df.empty:
        chart_df = weight_df.set_index("Visit date")[["Weight (kg)"]]
        st.line_chart(chart_df, y="Weight (kg)")
        st.dataframe(
            weight_df.assign(**{"Visit date": weight_df["Visit date"].dt.strftime("%d %b %Y")}),
            use_container_width=True, hide_index=True
        )
        if len(weight_df) >= 2:
            change = weight_df.iloc[-1]["Weight (kg)"] - weight_df.iloc[0]["Weight (kg)"]
            st.metric("Net recorded weight change", f"{change:+.1f} kg")
    else:
        st.info("A weight trend will appear when at least one visit has a readable date and weight.")

    st.markdown("---")
    st.subheader("Disease history and recurrence")
    st.caption(
        "This section summarizes diagnoses explicitly recorded in the visit pages "
        "and repeated symptom words in complaints. It does not diagnose a disease."
    )
    visit_detail_df, diagnosis_summary, symptom_summary = disease_history_analysis(
        st.session_state.visit_records
    )

    if not visit_detail_df.empty:
        recorded_count = int((visit_detail_df["Normalized diagnosis"].astype(str).str.strip() != "").sum())
        missing_count = len(visit_detail_df) - recorded_count
        repeated_count = int((diagnosis_summary["Visit_count"] >= 2).sum()) if not diagnosis_summary.empty else 0
        dc1, dc2, dc3 = st.columns(3)
        dc1.metric("Visits with recorded diagnosis", recorded_count)
        dc2.metric("Visits without diagnosis", missing_count)
        dc3.metric("Repeated recorded diagnoses", repeated_count)

        st.markdown("**Diagnosis history**")
        if diagnosis_summary.empty:
            st.info("No recorded diagnoses were extracted. Check the original visit pages and review fields.")
        else:
            display_diagnoses = diagnosis_summary.rename(columns={
                "Normalized diagnosis": "Recorded diagnosis",
                "Visit_count": "Visit count",
                "Source_pages": "Source PDF pages",
                "All_visits_reviewed": "All matching visits reviewed"
            }).copy()
            display_diagnoses["Pattern status"] = display_diagnoses["Visit count"].apply(
                lambda count: "Repeated in records" if count >= 2 else "Recorded once"
            )
            st.dataframe(display_diagnoses, use_container_width=True, hide_index=True)
            st.caption("A repeated label means the same diagnosis wording appears in multiple records; it is not proof of an active or recurring disease.")

        st.markdown("**Symptom recurrence (complaint text only)**")
        if symptom_summary.empty:
            st.info("No supported symptom keywords were found in the complaint fields.")
        else:
            st.dataframe(
                symptom_summary.rename(columns={
                    "Symptom term": "Symptom term",
                    "Visit_count": "Visits mentioning term",
                    "Source_pages": "Source PDF pages"
                }), use_container_width=True, hide_index=True
            )
            st.caption("Symptom terms are keyword matches from owner-reported complaints, not confirmed diagnoses.")

        with st.expander("Visit-by-visit diagnosis and symptom audit"):
            audit = visit_detail_df.drop(columns=["Normalized diagnosis", "Matched symptom terms"]).copy()
            audit["Visit date"] = audit["Visit date"].dt.strftime("%d %b %Y").fillna("Date not parsed")
            st.dataframe(audit, use_container_width=True, hide_index=True)

    st.caption(
        "One PDF page equals one visit record. Visits are kept separate; "
        "they are not merged into one consultation. Chronological sorting can "
        "be applied after dates have been checked."
    )

    st.header("4. Generate consolidated veterinary report")
    all_reviewed = all(v.get("verified", False) for v in st.session_state.visit_records)
    if not all_reviewed:
        st.warning(
            "At least one visit is not marked reviewed. You may still generate "
            "a draft, but it will be labelled as requiring verification."
        )

    if st.button("Generate consolidated PDF report", type="primary"):
        st.session_state.visit_pdf = build_visit_pdf(
            st.session_state.visit_records
        )
        st.success("Consolidated report generated.")

    if st.session_state.get("visit_pdf"):
        st.download_button(
            "Download consolidated veterinary report",
            data=st.session_state.visit_pdf,
            file_name="Pet_Consolidated_Visit_History.pdf",
            mime="application/pdf"
        )

st.markdown("---")
st.caption(
    "Pet HealthIQ | Demonstration prototype | "
    "Each source page is treated as a separate visit | "
    "Veterinary verification required"
)
