import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
model = SentenceTransformer('all-MiniLM-L6-v2')

df = pd.read_csv("parsed_resumes.csv")
df.fillna("", inplace=True) 

# Cleaning
required_cols = [
    'primary_domain',
    'primary_role',
    'highest_education',
    'education_field',
    'technical_skills_raw',
    'tools_platforms_raw',
    'project_summary'    
]

for col in required_cols:
    df = df[df[col].astype(str).str.strip() != ""]
    
df.reset_index(drop=True, inplace=True)  # reset index number after removal
print("Remaining rows after cleaning:", df.shape)
df_clean = df.copy()
df_clean.to_csv("cleaned_resumes.csv", index=False)

df['combined_text'] = df['experience_summary'] + " " + df['project_summary']
df['embeddings'] = df['combined_text'].apply(lambda x: model.encode(x))

def semantic_similarity_fast(row, job):
    job_emb = job_embeddings[job['role']]
    return cosine_similarity([row['embeddings']], [job_emb])[0][0]

skill_map = {
    "ml": "machine learning",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "power bi": "powerbi",
    "tableau": "data visualization",
    "aws": "amazon web services",
    "gcp": "google cloud platform",
    "azure": "microsoft azure",
    "ci/cd": "continuous integration",
    "js": "javascript",
    "ts": "typescript",
    "ms excel": "excel",
    "excel": "spreadsheet"
    
}

def normalize(text):
    text = str(text).lower()
    for k, v in skill_map.items():
        text = text.replace(k, v)
    return text

# Combine all candidate skills in one column
df['all_skills'] = (
    df['technical_skills_raw'].astype(str) + " " +
    df['tools_platforms_raw'].astype(str)
)
df['all_skills'] = df['all_skills'].apply(normalize)

jobs = [

{
    "role": "Data Scientist",
    "domain": "Data Science",
    "must_have_skills": ["python", "statistics", "sql", "data visualization", "powerbi"],
    "required_skills": ["python", "statistics", "sql","data visualization",
                        "tensorflow","nlp", "pytorch", "tableau", "powerbi","spark", "aws", "azure", "gcp","feature engineering"],
    "soft_skills": ["communication", "teamwork"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": ["computer","statistics","mathematics","data science"]
},

{
    "role": "Data Analyst",
    "domain": "Data Science",
    "must_have_skills": ["sql", "excel", "data cleaning", "reporting", "data visualization"],
    "required_skills": ["sql", "excel", "data cleaning","reporting","dashboard","business intelligence","data interpretation","data visualization","tableau", "powerbi", "aws "],
    "soft_skills": ["communication"],
    "soft_weight": 0.5,
    "experience": 2,
    "education": ["computer","statistics","mathematics","data science"]
},

{
    "role": "Machine Learning Engineer",
    "domain": "Data Science",
    "must_have_skills": ["python", "machine learning", "model deployment", "docker", "api development"],
    "required_skills": ["python", "machine learning", "deep learning", "api development","fastapi","flask","airflow","monitoring", "hugingface", 
                        "model deployment","tensorflow", "pytorch","mlflow", "docker", "kubernetes", "aws", "azure ml","Git"],
    "soft_skills": ["problem solving"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": ["computer","statistics","mathematics","business administration","data science"]
},

{
    "role": "Software Engineer",
    "domain": "IT",
    "must_have_skills": ["programming", "data structures", "algorithms", "oop", "git"],
    "required_skills": ["programming","data structures","algorithms","debugging","testing","rest api",
                        "apis","oop","system design","git", "docker","github", "jira", "aws", "azure", "gcp"],
    "soft_skills": ["problem solving"],
    "soft_weight": 0.5,
    "experience": 2,
    "education": ["computer","information technology"]
},

{
    "role": "Cloud Engineer",
    "domain": "IT",
    "must_have_skills": ["aws", "cloud", "linux", "docker", "kubernetes"],
    "required_skills": ["aws", "cloud", "linux","azure","gcp","python","java","devops",
                        "vpn","dns","docker","kubernetes", "terraform","cloud security"],
    "soft_skills": ["teamwork"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": ["computer","information technology"]
},

{
    "role": "DevOps Engineer",
    "domain": "IT",
    "must_have_skills": ["ci/cd", "linux", "cloud", "docker", "kubernetes"],
    "required_skills": ["ci/cd", "linux", "cloud","aws","azure","gcp",
                        "docker","kubernetes","jenkins", "terraform","monitoring",],
    "soft_skills": ["problem solving"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": ["computer","information technology"]
},

{
    "role": "Project Manager",
    "domain": "Management",
    "must_have_skills": ["management", "planning", "risk management", "stakeholder management", "agile"],
    "required_skills": ["management", "agile","scrum","waterfall","planning",
                        "risk management","jira", "scrum","resource allocation","budgeting","stakeholder management"],
    "soft_skills": ["leadership", "communication"],
    "soft_weight": 0.7,
    "experience": 5,
    "education": ["management","computer","information technology"]
},

{
    "role": "Business Analyst",
    "domain": "Management",
    "must_have_skills": ["analysis", "requirement gathering", "documentation", "business analysis", "sql"],
    "required_skills": ["analysis", "requirement gathering", "sql","documentation","business analysis","data interpretation",
                        "tableau","powerbi","ms excel","excel"],
    "soft_skills": ["communication"],
    "soft_weight": 0.7,
    "experience": 3,
    "education": ["management","business","information technology","finance"]
},

{
    "role": "HR Specialist",
    "domain": "HR",
    "must_have_skills": ["recruitment", "hr", "onboarding", "hris"],
    "required_skills": ["recruitment", "hr", "onboarding","hris","legal compliance",
                        "ats", "payroll"],
    "soft_skills": ["communication", "negotiation"],
    "soft_weight": 1,
    "experience": 2,
    "education": ["human resources","psychology"]
},

{
    "role": "Recruiter",
    "domain": "HR",
    "must_have_skills": ["recruitment", "screening", "sourcing", "talent acquisition"],
    "required_skills": ["recruitment", "screening","negotiation","ats","sourcing","talent acquisition","linkedin recruiting"],
    "soft_skills": ["communication"],
    "soft_weight": 1,
    "experience": 1,
    "education": ["human resources","psychology","business"]
},


{
    "role": "Legal Consultant",
    "domain": "Legal",
    "must_have_skills": ["legal", "contracts", "compliance", "legal research"],
    "required_skills": ["legal", "contracts", "compliance","risk management","audit", "risk","regulatory compliance","corporate law","legal research"],
    "soft_skills": ["communication","Problem Solving", "negotiation"],
    "soft_weight": 1,
    "experience": 3,
    "education": ["law"]
},

{
    "role": "Compliance Officer",
    "domain": "Legal",
    "must_have_skills": ["compliance", "audit", "risk assesment", "regulatory compliance"],
    "required_skills": ["compliance", "audit","analytics","legal","risk assesment","regulatory compliance","corporate law","legal research","governance","internal controls","policy management"],
    "soft_skills": ["attention to detail","problem-solving"],
    "soft_weight": 1,
    "experience": 3,
    "education": ["law","finance","business"]
}

]


job_embeddings = {}

for job in jobs:
    job_text = (job['role'] + " " +" ".join(job['must_have_skills']) + " " + " ".join(job['required_skills'])
)
    job_embeddings[job['role']] = model.encode(job_text)


vectorizer = TfidfVectorizer(ngram_range=(1,2))
vectorizer.fit(
    df['experience_summary'] + " " + df['project_summary']
)

def normalized_items(items):
    return [normalize(item).strip() for item in items if str(item).strip()]


def matched_items(text, items):
    text = normalize(text)
    matches = []

    for original_item, normalized_item in zip(items, normalized_items(items)):
        if normalized_item and normalized_item in text:
            matches.append(original_item)

    return list(dict.fromkeys(matches))


def required_skill_metrics(text, job):

    text = normalize(text)
    must_have_skills = job.get('must_have_skills', [])
    preferred_skills = job['required_skills']
    normalized_must_have = normalized_items(must_have_skills)
    normalized_preferred = normalized_items(preferred_skills)

    matched_must_have = []
    matched_preferred = []

    for original_skill, normalized_skill in zip(must_have_skills, normalized_must_have):
        if normalized_skill and normalized_skill in text:
            matched_must_have.append(original_skill)

    for original_skill, normalized_skill in zip(preferred_skills, normalized_preferred):
        if normalized_skill and normalized_skill in text:
            matched_preferred.append(original_skill)

    matched_must_have = list(dict.fromkeys(matched_must_have))
    matched_preferred = list(dict.fromkeys(matched_preferred))

    must_have_count = len(must_have_skills)
    preferred_count = len(preferred_skills)
    matched_must_have_count = len(matched_must_have)
    matched_preferred_count = len(matched_preferred)

    must_have_score = (
        matched_must_have_count / must_have_count
        if must_have_count else 0
    )

    preferred_score = (
        matched_preferred_count / preferred_count
        if preferred_count else 0
    )

    required_skill_score = (0.75 * must_have_score) + (0.25 * preferred_score)

    return {
        "matched_skills": matched_preferred,
        "matched_must_have_skills": matched_must_have,
        "matched_required_skill_count": matched_preferred_count,
        "required_skill_count": preferred_count,
        "matched_must_have_skill_count": matched_must_have_count,
        "must_have_skill_count": must_have_count,
        "must_have_skill_coverage": must_have_score,
        "required_skill_coverage": preferred_score,
        "required_skill_score": required_skill_score
    }


def skill_score(text, job):

    metrics = required_skill_metrics(text, job)
    skill_match_score = metrics["required_skill_score"]

    soft_matches = [
        soft for soft in job['soft_skills']
        if normalize(soft) in normalize(text)
    ]

    soft_score = (
        len(soft_matches) /
        max(len(job['soft_skills']), 1)
    ) * job['soft_weight']

    if (
        metrics["matched_must_have_skill_count"] == 0 and
        metrics["matched_required_skill_count"] == 0
    ):
        return 0.1

    return 0.8*skill_match_score + 0.2*soft_score

def experience_score(exp, req):
    return min(exp / req, 1)


domain_groups = {
    "Data Science": ["data science"],
    "IT": ["it", "software"],
    "Management": ["management"],
    "HR": ["hr"],
    "Legal": ["legal"]
}

domain_aliases = {
    alias: domain
    for domain, aliases in domain_groups.items()
    for alias in aliases
}


def candidate_domain_group(candidate_domain):
    return domain_aliases.get(str(candidate_domain).strip().lower(), "Other")


df['candidate_domain_group'] = df['primary_domain'].apply(candidate_domain_group)


def domain_score(cd, jd):
    cd = candidate_domain_group(cd)

    if cd == jd:
        return 1

    else:
        return 0

def education_score(candidate_field, job_education):

    candidate_field = str(candidate_field).lower()

    for edu in job_education:

        if edu in candidate_field:
            return 1

    return 0.5


def tfidf_similarity(row, job):
    text = str(row['experience_summary']) + " " + str(row['project_summary'])
    job_text = job['role'] + " " + " ".join(job['required_skills'])

    v1 = vectorizer.transform([text])
    v2 = vectorizer.transform([job_text])

    return cosine_similarity(v2, v1)[0][0]

def quality_score(row):
    return min(row['resume_length_words']/1000,1)*0.4 + row['profile_completeness_score']*0.6


def combined_similarity(row, job):

    text = str(row['experience_summary']) + " " + str(row['project_summary'])
    job_text = job['role'] + " " + " ".join(job['required_skills'])

    tfidf_sim = tfidf_similarity(row, job)
    semantic_sim = semantic_similarity_fast(row, job)

    return 0.5 * tfidf_sim + 0.5 * semantic_sim



def role_flag_bonus(row, job):

    if job['role'] == "Data Scientist":
        return row['ml_experience_flag']

    elif job['role'] == "Data Analyst":
        return row['ml_experience_flag'] * 0.5

    elif job['role'] == "Machine Learning Engineer":
        return row['ml_experience_flag']

    elif job['role'] == "Cloud Engineer":
        return row['cloud_experience_flag']

    elif job['role'] == "DevOps Engineer":
        return row['cloud_experience_flag']

    elif job['role'] == "Project Manager":
        return row['project_management_experience_flag']

    elif job['role'] == "Business Analyst":
        return row['documentation_heavy_role_flag']

    elif job['role'] == "HR Specialist":
        return row['client_facing_experience_flag']

    elif job['role'] == "Legal Consultant":
        return row['compliance_experience_flag']

    return 0

def explain_shortlist(row, job):

    reasons = []

    
    required_matches = matched_items(
        row['all_skills'],
        job['required_skills']
    )

    soft_matches = matched_items(
        row['soft_skills_raw'] + " " + row['experience_summary'],
        job['soft_skills']
    )

    if required_matches:
        reasons.append(
            "Matched skills: " +
            ", ".join(required_matches[:5])
        )

    
    if row['years_experience'] >= job['experience']:
        reasons.append(
            f"Meets experience requirement ({row['years_experience']} yrs)"
        )


    if domain_score(
        row['primary_domain'],
        job['domain']
    ) >= 0.7:

        reasons.append("Relevant domain background")

   
    if education_score(
        row['education_field'],
        job['education']
    ) == 1:

        reasons.append("Relevant education")

    
    if soft_matches:
        reasons.append(
            "Soft skills: " +
            ", ".join(soft_matches[:3])
        )

    
    if role_flag_bonus(row, job) == 1:
        reasons.append(
            "Role-specific experience detected"
        )


    if not reasons:
        return (
            "Balanced profile based on semantic similarity, "
            "resume quality, and domain relevance"
        )

    return "; ".join(reasons)
# final score
def compute_score_components(row, job):

    text = normalize(row['all_skills'])
    skill_metrics = required_skill_metrics(text, job)

    s_score = skill_score(text, job)
    e_score = experience_score(row['years_experience'], job['experience'])
    d_score = domain_score(row['primary_domain'], job['domain'])
    ed_score = education_score(row['education_field'], job['education'])
    sim_score = combined_similarity(row, job)
    q_score = quality_score(row)

    flag_bonus = role_flag_bonus(row, job)

    final = (
        0.30*s_score +
        0.20*e_score +
        0.10*d_score +
        0.10*ed_score +
        0.15*sim_score +
        0.10*q_score +
        0.05*flag_bonus   # NEW
    )

    return {
        "matched_must_have_skill_count": skill_metrics["matched_must_have_skill_count"],
        "must_have_skill_count": skill_metrics["must_have_skill_count"],
        "must_have_skill_coverage": skill_metrics["must_have_skill_coverage"],
        "matched_required_skill_count": skill_metrics["matched_required_skill_count"],
        "required_skill_count": skill_metrics["required_skill_count"],
        "required_skill_coverage": skill_metrics["required_skill_coverage"],
        "skill_score": s_score,
        "experience_score": e_score,
        "domain_score": d_score,
        "education_score": ed_score,
        "similarity_score": sim_score,
        "quality_score": q_score,
        "role_flag_bonus": flag_bonus,
        "final_score": final
    }

def compute_score(row, job):
    return compute_score_components(row, job)["final_score"]


def is_deserving_candidate(components):
    return (
        components["domain_score"] == 1 and
        components["matched_must_have_skill_count"] > 0 and
        components["experience_score"] >= 0.5 and
        components["education_score"] >= 0.5
    )

scored_rows = []

for domain in domain_groups:

    print(f"\n========== {domain} DOMAIN ==========\n")

    df_domain = df[df['candidate_domain_group'] == domain]

    if df_domain.empty:
        print("No candidates\n")
        continue

    # Get roles in this domain
    domain_jobs = [job for job in jobs if job['domain'] == domain]

    for job in domain_jobs:

        print(f"\n---- Role: {job['role']} ----\n")

        score_rows = []

        for _, row in df_domain.iterrows():
            components = compute_score_components(row, job)
            output_row = row.drop(labels=['embeddings']).to_dict()
            output_row.update({
                "job_domain": job['domain'],
                "job_role": job['role'],
                "required_experience": job['experience'],
                "must_have_skills": ", ".join(job.get('must_have_skills', [])),
                "required_core_skills": ", ".join(job['required_skills']),
                "matched_must_have_skills": ", ".join(matched_items(row['all_skills'], job.get('must_have_skills', []))),
                "matched_core_skills": ", ".join(matched_items(row['all_skills'], job['required_skills'])),
                "deserving_candidate": is_deserving_candidate(components),
                "shortlist_explanation": explain_shortlist(row, job),
                **components
            })
            score_rows.append(output_row)

        df_temp = pd.DataFrame(score_rows).sort_values(by='final_score', ascending=False)
        df_temp['role_rank'] = range(1, len(df_temp) + 1)
        df_temp['eligible_role_rank'] = 0
        eligible_index = df_temp[df_temp['deserving_candidate']].index
        df_temp.loc[eligible_index, 'eligible_role_rank'] = list(range(1, len(eligible_index) + 1))
        df_temp['shortlisted'] = (
            df_temp['deserving_candidate'] &
            (df_temp['eligible_role_rank'] <= 5)
        )
        scored_rows.extend(df_temp.to_dict('records'))

        print(df_temp[df_temp['shortlisted']][['candidate_id','final_score']].head(5).rename(columns={'final_score': 'score'}))


df_final = pd.DataFrame(scored_rows)
try:
    df_final.to_csv("final_scored_dataset.csv", index=False)
    print("\nSaved role-level scored dataset: final_scored_dataset.csv", df_final.shape)
except PermissionError:
    fallback_path = "final_scored_dataset_updated.csv"
    df_final.to_csv(fallback_path, index=False)
    print(f"\nCould not overwrite final_scored_dataset.csv because it is open or locked. Saved role-level scored dataset: {fallback_path}", df_final.shape)
