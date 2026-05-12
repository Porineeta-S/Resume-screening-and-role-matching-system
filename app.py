from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from utils import (
    domain_score,
    education_score,
    experience_score,
    normalize,
    quality_score,
    skill_score,
    tfidf_similarity,
    semantic_similarity,
)


APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent


JOBS = [
    {
        "role": "Data Scientist",
        "domain": "Data Science",
        "core_skills": ["python", "machine learning", "statistics", "sql"],
        "tools": ["tensorflow", "pytorch", "powerbi", "tableau"],
        "soft_skills": ["communication", "teamwork"],
        "soft_weight": 0.5,
        "experience": 3,
        "education": "computer",
    },
    {
        "role": "Data Analyst",
        "domain": "Data Science",
        "core_skills": ["sql", "excel", "data analysis"],
        "tools": ["powerbi", "tableau"],
        "soft_skills": ["communication"],
        "soft_weight": 0.5,
        "experience": 2,
        "education": "statistics",
    },
    {
        "role": "Machine Learning Engineer",
        "domain": "Data Science",
        "core_skills": ["python", "machine learning", "deep learning"],
        "tools": ["tensorflow", "pytorch"],
        "soft_skills": ["problem solving"],
        "soft_weight": 0.5,
        "experience": 3,
        "education": "computer",
    },
    {
        "role": "Software Engineer",
        "domain": "IT",
        "core_skills": ["java", "python", "data structures"],
        "tools": ["git", "docker"],
        "soft_skills": ["problem solving"],
        "soft_weight": 0.5,
        "experience": 2,
        "education": "computer",
    },
    {
        "role": "Cloud Engineer",
        "domain": "IT",
        "core_skills": ["cloud", "aws", "linux"],
        "tools": ["docker", "kubernetes"],
        "soft_skills": ["teamwork"],
        "soft_weight": 0.5,
        "experience": 3,
        "education": "computer",
    },
    {
        "role": "DevOps Engineer",
        "domain": "IT",
        "core_skills": ["ci cd", "linux", "cloud"],
        "tools": ["jenkins", "docker"],
        "soft_skills": ["problem solving"],
        "soft_weight": 0.5,
        "experience": 3,
        "education": "computer",
    },
    {
        "role": "Project Manager",
        "domain": "Management",
        "core_skills": ["management", "agile", "planning"],
        "tools": ["jira", "scrum"],
        "soft_skills": ["leadership", "communication"],
        "soft_weight": 0.7,
        "experience": 5,
        "education": "management",
    },
    {
        "role": "Business Analyst",
        "domain": "Management",
        "core_skills": ["requirement gathering", "analysis"],
        "tools": ["excel", "sql"],
        "soft_skills": ["communication"],
        "soft_weight": 0.7,
        "experience": 3,
        "education": "management",
    },
    {
        "role": "HR Specialist",
        "domain": "HR",
        "core_skills": ["recruitment", "hr", "onboarding"],
        "tools": ["ats", "payroll"],
        "soft_skills": ["communication", "negotiation"],
        "soft_weight": 1,
        "experience": 2,
        "education": "hr",
    },
    {
        "role": "Recruiter",
        "domain": "HR",
        "core_skills": ["recruitment", "screening"],
        "tools": ["ats"],
        "soft_skills": ["communication"],
        "soft_weight": 1,
        "experience": 1,
        "education": "hr",
    },
    {
        "role": "Legal Consultant",
        "domain": "Legal",
        "core_skills": ["legal", "contracts", "compliance"],
        "tools": ["audit", "risk"],
        "soft_skills": ["communication", "negotiation"],
        "soft_weight": 1,
        "experience": 3,
        "education": "law",
    },
    {
        "role": "Compliance Officer",
        "domain": "Legal",
        "core_skills": ["compliance", "audit"],
        "tools": ["risk"],
        "soft_skills": ["attention to detail"],
        "soft_weight": 1,
        "experience": 3,
        "education": "law",
    },
]


FLAG_KEYWORDS = {
    "ml_experience_flag": [
        "machine learning",
        "deep learning",
        "tensorflow",
        "pytorch",
        "nlp",
    ],
    "cloud_experience_flag": [
        "aws",
        "azure",
        "gcp",
        "cloud",
        "docker",
        "kubernetes",
    ],
    "project_management_experience_flag": [
        "project management",
        "agile",
        "scrum",
        "jira",
    ],
    "documentation_heavy_role_flag": [
        "documentation",
        "reporting",
        "requirement gathering",
    ],
    "client_facing_experience_flag": [
        "client",
        "customer",
        "stakeholder",
        "negotiation",
    ],
    "compliance_experience_flag": [
        "compliance",
        "audit",
        "risk management",
        "governance",
    ],
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(APP_DIR / "final_model.pkl")
    tfidf = joblib.load(APP_DIR / "tfidf.pkl")
    features = joblib.load(APP_DIR / "feature_columns.pkl")
    sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    return model, tfidf, features, sbert_model


@st.cache_data
def load_original_outputs():
    scored_path = ROOT_DIR / "ml_scored_candidates.csv"
    resumes_path = ROOT_DIR / "cleaned_resumes.csv"

    scored_df = pd.read_csv(scored_path)

    if resumes_path.exists():
        resume_cols = [
            "candidate_id",
            "candidate_name",
            "resume_file_name",
            "primary_domain",
            "years_experience",
            "education_field",
            "technical_skills_raw",
            "tools_platforms_raw",
            "experience_summary",
            "project_summary",
        ]
        resumes_df = pd.read_csv(resumes_path, usecols=lambda col: col in resume_cols)
        scored_df = scored_df.merge(resumes_df, on="candidate_id", how="left")

    return scored_df


def get_job(role):
    return next(job for job in JOBS if job["role"] == role)


def get_first_value(row, names, default=""):
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def as_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def build_resume_text(row):
    explicit_text = get_first_value(row, ["cleaned_resume", "Resume", "resume"], "")
    if str(explicit_text).strip():
        return normalize(explicit_text)

    text_parts = [
        get_first_value(row, ["technical_skills_raw", "skills"], ""),
        get_first_value(row, ["tools_platforms_raw", "tools"], ""),
        get_first_value(row, ["soft_skills_raw"], ""),
        get_first_value(row, ["experience_summary"], ""),
        get_first_value(row, ["project_summary"], ""),
        get_first_value(row, ["key_achievements"], ""),
    ]
    return normalize(" ".join(str(part) for part in text_parts))


def build_job_text(job):
    return " ".join(
        [
            job["role"],
            job["domain"],
            " ".join(job["core_skills"]),
            " ".join(job["tools"]),
            " ".join(job["soft_skills"]),
        ]
    )


def infer_flags(row, cleaned_text):
    flags = {}
    for flag_name, keywords in FLAG_KEYWORDS.items():
        existing_value = get_first_value(row, [flag_name], None)
        if existing_value is not None and str(existing_value).strip() != "":
            flags[flag_name] = int(as_float(existing_value, 0))
        else:
            flags[flag_name] = int(any(keyword in cleaned_text for keyword in keywords))
    return flags


def role_flag_bonus(flags, job):
    role = job["role"]

    if role in {"Data Scientist", "Machine Learning Engineer"}:
        return flags["ml_experience_flag"]
    if role == "Data Analyst":
        return flags["ml_experience_flag"] * 0.5
    if role in {"Cloud Engineer", "DevOps Engineer"}:
        return flags["cloud_experience_flag"]
    if role == "Project Manager":
        return flags["project_management_experience_flag"]
    if role == "Business Analyst":
        return flags["documentation_heavy_role_flag"]
    if role in {"HR Specialist", "Recruiter"}:
        return flags["client_facing_experience_flag"]
    if role in {"Legal Consultant", "Compliance Officer"}:
        return flags["compliance_experience_flag"]

    return 0


def explain_candidate(row, job, scores, flags, shortlisted_by_rules):
    reasons = []
    cleaned_text = scores["cleaned_text"]
    matched_skills = [
        skill for skill in job["core_skills"] + job["tools"]
        if normalize(skill) in cleaned_text
    ]

    if shortlisted_by_rules:
        reasons.append("Passed rule-based ATS filtering")
    else:
        reasons.append("Ranked below ATS shortlist threshold")

    if matched_skills:
        reasons.append("Matched skills: " + ", ".join(matched_skills[:5]))
    if scores["exp"] >= 1:
        reasons.append(f"Meets experience requirement ({scores['years_experience']:.0f} yrs)")
    if scores["domain"] >= 1:
        reasons.append("Relevant domain background")
    if scores["edu"] >= 1:
        reasons.append("Relevant education")
    if scores["hybrid_similarity"] >= 0.45:
        reasons.append("Strong TF-IDF and SBERT similarity")
    if role_flag_bonus(flags, job) > 0:
        reasons.append("Role-specific experience detected")

    return "; ".join(reasons)


def score_uploaded_resumes(df, job, top_n):
    model, tfidf, features, sbert_model = load_artifacts()
    job_text = build_job_text(job)
    scored_rows = []

    progress = st.progress(0, text="Running rule-based ATS filtering")

    for position, (index, row) in enumerate(df.fillna("").iterrows(), start=1):
        cleaned_text = build_resume_text(row)
        years_experience = as_float(
            get_first_value(row, ["years_experience", "experience"], 0),
            0,
        )
        education_field = str(
            get_first_value(row, ["education_field", "education", "highest_education"], "")
        )
        primary_domain = str(get_first_value(row, ["primary_domain", "domain"], ""))
        profile_quality = as_float(
            get_first_value(row, ["profile_completeness_score", "quality_score"], 0.7),
            0.7,
        )

        skill = skill_score(cleaned_text, job)
        exp = experience_score(years_experience, job["experience"])
        domain = domain_score(primary_domain, job["domain"])
        edu = education_score(education_field, job["education"])
        quality = quality_score(profile_quality)
        rule_filter_score = 0.35 * skill + 0.25 * exp + 0.20 * domain + 0.10 * edu + 0.10 * quality
        ats_shortlisted = rule_filter_score >= 0.45

        scored_rows.append(
            {
                "source_index": index,
                "row": row,
                "cleaned_text": cleaned_text,
                "years_experience": years_experience,
                "education_field": education_field,
                "primary_domain": primary_domain,
                "profile_quality": profile_quality,
                "skill": skill,
                "exp": exp,
                "domain": domain,
                "edu": edu,
                "quality": quality,
                "rule_filter_score": rule_filter_score,
                "ats_shortlisted": ats_shortlisted,
            }
        )

        progress.progress(position / max(len(df), 1), text="Running rule-based ATS filtering")

    shortlist = [item for item in scored_rows if item["ats_shortlisted"]]
    if not shortlist:
        shortlist = sorted(scored_rows, key=lambda item: item["rule_filter_score"], reverse=True)[:top_n]

    progress.progress(0, text="Calculating TF-IDF, SBERT, hybrid score, and ML prediction")
    results = []

    for position, item in enumerate(shortlist, start=1):
        row = item["row"]
        cleaned_text = item["cleaned_text"]
        flags = infer_flags(row, cleaned_text)

        tfidf_sim = tfidf_similarity(cleaned_text, job_text, tfidf)
        sbert_sim = semantic_similarity(cleaned_text, job_text, sbert_model)
        hybrid_similarity = 0.5 * tfidf_sim + 0.5 * sbert_sim

        input_dict = {
            "skill": item["skill"],
            "exp": item["exp"],
            "sim": hybrid_similarity,
            "domain": item["domain"],
            "edu": item["edu"],
            "quality": item["quality"],
            **flags,
        }
        input_data = pd.DataFrame([input_dict])

        for feature in features:
            if feature not in input_data.columns:
                input_data[feature] = 0

        input_data = input_data[features]
        ml_score = model.predict_proba(input_data)[0][1]
        bonus = role_flag_bonus(flags, job)
        rule_score = (
            0.30 * item["skill"]
            + 0.20 * item["exp"]
            + 0.10 * item["domain"]
            + 0.10 * item["edu"]
            + 0.10 * hybrid_similarity
            + 0.20 * item["quality"]
            + 0.05 * bonus
        )
        fit_score = 0.5 * rule_score + 0.5 * ml_score

        scores = {
            **item,
            "tfidf_similarity": tfidf_sim,
            "sbert_similarity": sbert_sim,
            "hybrid_similarity": hybrid_similarity,
        }

        result = row.to_dict()
        result.update(
            {
                "candidate_id": get_first_value(row, ["candidate_id", "Candidate_ID"], item["source_index"]),
                "candidate_name": get_first_value(row, ["candidate_name", "name", "Name"], ""),
                "selected_job_role": job["role"],
                "ats_shortlisted": item["ats_shortlisted"],
                "rule_filter_score": round(item["rule_filter_score"], 4),
                "tfidf_similarity": round(tfidf_sim, 4),
                "sbert_similarity": round(sbert_sim, 4),
                "hybrid_similarity": round(hybrid_similarity, 4),
                "ml_score": round(ml_score, 4),
                "fit_score": round(fit_score * 100, 2),
                "explanation": explain_candidate(row, job, scores, flags, item["ats_shortlisted"]),
            }
        )
        results.append(result)

        progress.progress(position / max(len(shortlist), 1), text="Calculating TF-IDF, SBERT, hybrid score, and ML prediction")

    progress.empty()

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="fit_score", ascending=False).reset_index(drop=True)
    results_df["final_rank"] = results_df.index + 1
    return results_df


def prepare_precomputed_results(job_role):
    df = load_original_outputs()
    role_df = df[df["job_role"] == job_role].copy()

    if role_df.empty:
        return role_df

    role_df["fit_score"] = (role_df["final_score"].astype(float) * 100).round(2)
    role_df["explanation"] = role_df["explanation"].fillna(
        "Hybrid score from ml_hybrid_model.py"
    )
    role_df = role_df.sort_values(by="fit_score", ascending=False).reset_index(drop=True)
    role_df["final_rank"] = role_df.index + 1
    return role_df


def display_results(results_df, top_n):
    st.subheader("Final Ranking")

    priority_columns = [
        "final_rank",
        "candidate_id",
        "candidate_name",
        "job_role",
        "selected_job_role",
        "fit_score",
        "explanation",
        "ats_shortlisted",
        "rule_filter_score",
        "tfidf_similarity",
        "sbert_similarity",
        "hybrid_similarity",
        "ml_score",
    ]
    ordered_columns = [
        column for column in priority_columns if column in results_df.columns
    ] + [
        column for column in results_df.columns if column not in priority_columns
    ]

    st.dataframe(results_df[ordered_columns], use_container_width=True)

    st.subheader("Top Candidates")
    st.dataframe(results_df[ordered_columns].head(top_n), use_container_width=True)


st.set_page_config(page_title="Hybrid Resume Screening System", layout="wide")

st.title("Hybrid Resume Screening System")
st.caption("All resumes -> Rule-Based ATS Filtering -> TF-IDF -> SBERT -> Hybrid Score -> ML Prediction -> Final Ranking")

job_role = st.selectbox("Select Job Role", [job["role"] for job in JOBS])
job = get_job(job_role)

data_source = st.radio(
    "Resume Dataset",
    [
        "Use original computed results",
        "Upload parsed resume CSV and calculate",
    ],
    horizontal=True,
)

top_n = st.slider("Number of top candidates", 1, 25, 5)

if data_source == "Use original computed results":
    st.info("Showing the already-computed hybrid ML results from ml_hybrid_model.py.")

    try:
        results_df = prepare_precomputed_results(job_role)
    except FileNotFoundError as exc:
        st.error(f"Required output file is missing: {exc.filename}")
        st.stop()

    if results_df.empty:
        st.warning("No precomputed candidates found for this role.")
    else:
        display_results(results_df, top_n)

else:
    uploaded_file = st.file_uploader(
        "Upload a parsed resume CSV with columns like cleaned_resume or cleaned_resumes.csv fields",
        type=["csv"],
    )

    if uploaded_file is None:
        st.warning("Upload a parsed resume CSV to calculate fit scores.")
        st.stop()

    uploaded_df = pd.read_csv(uploaded_file)
    st.write(f"Loaded {len(uploaded_df)} resumes.")

    if st.button("Analyze Candidates", type="primary"):
        results_df = score_uploaded_resumes(uploaded_df, job, top_n)

        if results_df.empty:
            st.warning("No candidates could be scored from the uploaded CSV.")
        else:
            display_results(results_df, top_n)

