from sklearn.metrics.pairwise import cosine_similarity

# =========================
# NORMALIZATION
# =========================

skill_map = {

    "ml": "machine learning",
    "machinelearning": "machine learning",
    "ai": "artificial intelligence",
    "dl": "deep learning",
    "nlp": "natural language processing",

    "power bi": "powerbi",
    "power-bi": "powerbi",
    "tableau": "data visualization",
    "excel": "spreadsheet",

    "py": "python",
    "js": "javascript",
    "aws": "amazon web services",
    "gcp": "google cloud",
    "azure": "microsoft azure",

    "ci cd": "ci/cd",
    "ci/cd": "ci cd",

    "data analytics": "data analysis",
    "analysis": "data analysis"
}


def normalize(text):

    text = str(text).lower()

    for k, v in skill_map.items():
        text = text.replace(k, v)

    return text


# =========================
# SKILL SCORE
# =========================

def skill_score(text, job):

    text = normalize(text)

    text_set = set(text.split())

    score = (
        len(
            set(job['core_skills']) &
            text_set
        )
        /
        len(job['core_skills'])
    )

    if score == 0:
        return 0.1

    return score


# =========================
# EXPERIENCE SCORE
# =========================

def experience_score(exp, req):

    return min(exp / req, 1)


# =========================
# DOMAIN SCORE
# =========================

domain_groups = {

    "Data Science": ["Data Science"],

    "IT": ["IT", "Software"],

    "Management": ["Management"],

    "HR": ["HR"],

    "Legal": ["Legal"]
}


def domain_score(candidate_domain, job_domain):

    if candidate_domain in domain_groups.get(
        job_domain,
        [job_domain]
    ):
        return 1

    return 0.3


# =========================
# EDUCATION SCORE
# =========================

def education_score(
    candidate_education,
    job_education
):

    if job_education in str(
        candidate_education
    ).lower():

        return 1

    return 0.5


# =========================
# TF-IDF SIMILARITY
# =========================

def tfidf_similarity(
    cleaned_text,
    job_text,
    tfidf
):

    resume_tfidf = tfidf.transform(
        [cleaned_text]
    )

    job_tfidf = tfidf.transform(
        [job_text]
    )

    return cosine_similarity(
        resume_tfidf,
        job_tfidf
    )[0][0]


# =========================
# SEMANTIC SIMILARITY
# =========================

def semantic_similarity(
    cleaned_text,
    job_text,
    sbert_model
):

    resume_emb = sbert_model.encode(
        [cleaned_text]
    )

    job_emb = sbert_model.encode(
        [job_text]
    )

    return cosine_similarity(
        resume_emb,
        job_emb
    )[0][0]


# =========================
# HYBRID SIMILARITY
# =========================

def combined_similarity(
    cleaned_text,
    job_text,
    tfidf,
    sbert_model
):

    tfidf_sim = tfidf_similarity(
        cleaned_text,
        job_text,
        tfidf
    )

    semantic_sim = semantic_similarity(
        cleaned_text,
        job_text,
        sbert_model
    )

    return (
        0.5 * tfidf_sim +
        0.5 * semantic_sim
    )


# =========================
# QUALITY SCORE
# =========================

def quality_score(profile_quality):

    return profile_quality