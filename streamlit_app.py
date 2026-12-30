"""Streamlit web app for the ATS Resume Evaluator.

Run locally:
    venv/Scripts/python.exe -m streamlit run streamlit_app.py

The score and keyword checks are the same as the command-line tool in
ats_evaluator.py. The app also shows a JSON report you can download.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import altair as alt
import pandas as pd
import pdfplumber
import streamlit as st

from ats_evaluator import (
    DEFAULT_JOB_DESCRIPTION,
    _presence,
    _weighted_section_texts,
    evaluate_text,
    normalize_text,
    report_sections,
    validate_text,
)

MAX_PDF_BYTES = 10 * 1024 * 1024
REPORT_MIME = "application/json"


def extract_pdf_bytes(data: bytes) -> str:
    """Return all text from PDF data uploaded in the browser."""
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = (page.extract_text() or "" for page in pdf.pages)
        return "\n".join(pages).strip()


def build_report(
    resume_text: str,
    jd_text: str,
    top_n: int = 10,
    resume_name: str = "",
) -> dict:
    """Return the score breakdown, section report, and chart data."""
    resume_text = validate_text(resume_text, "Resume text")
    jd_text = validate_text(jd_text, "Job description")
    result = evaluate_text(resume_text, jd_text, top_n=top_n)
    present_sections, missing_sections = report_sections(resume_text)

    resume_parts = _weighted_section_texts(normalize_text(resume_text))
    missing_presence = {
        keyword: _presence(resume_parts, keyword)
        for keyword in result["missing_keywords"]
    }

    return {
        "resume": resume_name,
        "overall": result["overall"],
        "semantic_similarity": result["semantic_similarity"],
        "keyword_coverage": result["keyword_coverage"],
        "section_completeness": result["section_completeness"],
        "missing_keywords": result["missing_keywords"],
        "missing_keyword_presence": missing_presence,
        "sections_present": present_sections,
        "sections_missing": missing_sections,
    }


def render_app() -> None:
    st.set_page_config(
        page_title="ATS Resume Evaluator",
        page_icon="📄",
        layout="wide",
    )
    st.title("ATS Resume Evaluator")
    st.caption(
        "Compare a resume PDF with a job description. The score shows how "
        "well the texts match, not the candidate's ability."
    )

    uploaded_file = st.file_uploader(
        "Upload your resume (PDF)", type=["pdf"], accept_multiple_files=False
    )
    jd_text = st.text_area(
        "Job description", value=DEFAULT_JOB_DESCRIPTION, height=180
    )

    if uploaded_file is None:
        st.info("Upload a resume PDF to get the score breakdown.")
        return

    pdf_bytes = uploaded_file.getvalue()
    if len(pdf_bytes) > MAX_PDF_BYTES:
        st.error("The PDF is too large. The limit is 10 MB.")
        return

    try:
        resume_text = extract_pdf_bytes(pdf_bytes)
        report = build_report(
            resume_text, jd_text, resume_name=uploaded_file.name
        )
    except ValueError as error:
        st.error(f"Error: {error}")
        return
    except Exception:
        st.error("Error: The uploaded PDF could not be read as a resume.")
        return

    metric_columns = st.columns(4)
    metric_columns[0].metric("Overall score", f"{report['overall']:.1f}/100")
    metric_columns[1].metric(
        "Semantic similarity", f"{report['semantic_similarity']:.1f}/100"
    )
    metric_columns[2].metric(
        "Keyword coverage", f"{report['keyword_coverage']:.2f}"
    )
    metric_columns[3].metric(
        "Section completeness", f"{report['section_completeness']:.2f}"
    )

    st.subheader("Missing keywords")
    presence = report["missing_keyword_presence"]
    if presence:
        st.caption(
            "Current credit for each missing keyword. 1.0 means full credit "
            "(in SKILLS or EXPERIENCE). 0 means the keyword is absent. "
            "A keyword in SUMMARY or EDUCATION gets only part of the credit."
        )
        chart_rows = [
            {"Missing keyword": keyword, "Current credit (%)": round(credit * 100, 1)}
            for keyword, credit in presence.items()
        ]
        chart = (
            alt.Chart(pd.DataFrame(chart_rows))
            .mark_bar()
            .encode(
                x=alt.X("Missing keyword:N", sort=None, title="Missing keyword"),
                y=alt.Y(
                    "Current credit (%):Q",
                    title="Current credit (%)",
                    scale=alt.Scale(domain=[0, 100]),
                ),
            )
            .properties(height=300)
        )
        st.altair_chart(chart, width="stretch")
        st.write("Missing keywords: " + ", ".join(report["missing_keywords"]))
    else:
        st.success("No missing keywords. The resume covers all top keywords.")

    st.subheader("Sections")
    st.write(
        "Sections found: "
        + (", ".join(report["sections_present"]) or "none")
    )
    st.write(
        "Sections missing: "
        + (", ".join(report["sections_missing"]) or "none")
    )

    report_json = json.dumps(report, indent=2)
    download_name = f"{Path(uploaded_file.name).stem}_ats_report.json"
    st.download_button(
        "Download JSON report",
        data=report_json,
        file_name=download_name,
        mime=REPORT_MIME,
    )


if __name__ == "__main__":
    render_app()
