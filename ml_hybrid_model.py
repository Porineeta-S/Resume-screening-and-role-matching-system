# ======================
# IMPORTS
# ======================
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
#from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

import joblib

df = pd.read_csv("cleaned_resumes.csv")
df.fillna("", inplace=True)

model = SentenceTransformer('all-MiniLM-L6-v2')

df['combined_text'] = df['experience_summary'] + " " + df['project_summary']
df['embeddings'] = df['combined_text'].apply(lambda x: model.encode(x))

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
jobs = [

{
    "role": "Data Scientist",
    "domain": "Data Science",
    "core_skills": ["python","machine learning","statistics","sql"],
    "tools": ["tensorflow","pytorch","powerbi","tableau"],
    "soft_skills": ["communication","teamwork"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": "computer"
},

{
    "role": "Data Analyst",
    "domain": "Data Science",
    "core_skills": ["sql","excel","data analysis"],
    "tools": ["powerbi","tableau"],
    "soft_skills": ["communication"],
    "soft_weight": 0.5,
    "experience": 2,
    "education": "statistics"
},

{
    "role": "Machine Learning Engineer",
    "domain": "Data Science",
    "core_skills": ["python","machine learning","deep learning"],
    "tools": ["tensorflow","pytorch"],
    "soft_skills": ["problem solving"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": "computer"
},

{
    "role": "Software Engineer",
    "domain": "IT",
    "core_skills": ["java","python","data structures"],
    "tools": ["git","docker"],
    "soft_skills": ["problem solving"],
    "soft_weight": 0.5,
    "experience": 2,
    "education": "computer"
},

{
    "role": "Cloud Engineer",
    "domain": "IT",
    "core_skills": ["cloud","aws","linux"],
    "tools": ["docker","kubernetes"],
    "soft_skills": ["teamwork"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": "computer"
},

{
    "role": "DevOps Engineer",
    "domain": "IT",
    "core_skills": ["ci cd","linux","cloud"],
    "tools": ["jenkins","docker"],
    "soft_skills": ["problem solving"],
    "soft_weight": 0.5,
    "experience": 3,
    "education": "computer"
},

{
    "role": "Project Manager",
    "domain": "Management",
    "core_skills": ["management","agile","planning"],
    "tools": ["jira","scrum"],
    "soft_skills": ["leadership","communication"],
    "soft_weight": 0.7,
    "experience": 5,
    "education": "management"
},

{
    "role": "Business Analyst",
    "domain": "Management",
    "core_skills": ["requirement gathering","analysis"],
    "tools": ["excel","sql"],
    "soft_skills": ["communication"],
    "soft_weight": 0.7,
    "experience": 3,
    "education": "management"
},

{
    "role": "HR Specialist",
    "domain": "HR",
    "core_skills": ["recruitment","hr","onboarding"],
    "tools": ["ats","payroll"],
    "soft_skills": ["communication","negotiation"],
    "soft_weight": 1,
    "experience": 2,
    "education": "hr"
},

{
    "role": "Recruiter",
    "domain": "HR",
    "core_skills": ["recruitment","screening"],
    "tools": ["ats"],
    "soft_skills": ["communication"],
    "soft_weight": 1,
    "experience": 1,
    "education": "hr"
},

{
    "role": "Legal Consultant",
    "domain": "Legal",
    "core_skills": ["legal","contracts","compliance"],
    "tools": ["audit","risk"],
    "soft_skills": ["communication","negotiation"],
    "soft_weight": 1,
    "experience": 3,
    "education": "law"
},

{
    "role": "Compliance Officer",
    "domain": "Legal",
    "core_skills": ["compliance","audit"],
    "tools": ["risk"],
    "soft_skills": ["attention to detail"],
    "soft_weight": 1,
    "experience": 3,
    "education": "law"
}
]

job_embeddings = {}
for job in jobs:
    job_text = job['role'] + " " + " ".join(job['core_skills'])
    job_embeddings[job['role']] = model.encode(job_text)

domain_groups = {
    "Data Science": ["Data Science"],
    "IT": ["IT", "Software"],
    "Management": ["Management"],
    "HR": ["HR"],
    "Legal": ["Legal"]
}

vectorizer = TfidfVectorizer()
vectorizer.fit(df['combined_text'])

joblib.dump(vectorizer, "tfidf.pkl")   #

# scoring
def skill_score(text, job):
    text_set = set(text.split())
    core = len(set(job['core_skills']) & text_set) / len(job['core_skills'])
    if core == 0:
        return 0.1
    return core

def experience_score(exp, req):
    return min(exp/req,1)

def domain_score(cd, jd):
    return 1 if cd in domain_groups.get(jd, [jd]) else 0.3

def is_domain_candidate(cd, jd):
    return cd in domain_groups.get(jd, [jd])

def education_score(cf, jf):
    return 1 if jf in str(cf).lower() else 0.5

def semantic_similarity(row, job):
    job_emb = job_embeddings[job['role']]
    return cosine_similarity([row['embeddings']], [job_emb])[0][0]

def quality_score(row):
    return row['profile_completeness_score']

role_label_map = {
    "Data Scientist": {"data scientist", "junior data scientist"},
    "Data Analyst": {"data analyst"},
    "Machine Learning Engineer": {"ml engineer", "machine learning engineer"},
    "Software Engineer": {
        "software engineer",
        "senior software engineer",
        "junior software engineer",
        "full stack developer",
    },
    "Cloud Engineer": {"cloud engineer"},
    "DevOps Engineer": {"devops engineer"},
    "Project Manager": {"project manager", "senior project manager", "project coordinator"},
    "Business Analyst": {"management consultant"},
    "HR Specialist": {"hr business partner", "hr manager", "hr executive"},
    "Recruiter": {"talent acquisition specialist"},
    "Legal Consultant": {"corporate lawyer", "legal associate", "litigation lawyer"},
    "Compliance Officer": {"compliance officer"},
}

def role_match_label(primary_role, job_role):
    return int(str(primary_role).strip().lower() in role_label_map.get(job_role, set()))

# feature calculation
rows = []

for _, row in df.iterrows():
    for job in jobs:

        if not is_domain_candidate(row['primary_domain'], job['domain']):
            continue

        text = normalize(row['technical_skills_raw'])

        s = skill_score(text, job)
        e = experience_score(row['years_experience'], job['experience'])
        d = domain_score(row['primary_domain'], job['domain'])
        ed = education_score(row['education_field'], job['education'])
        sim = semantic_similarity(row, job)
        q = quality_score(row)

        rule_score = 0.3*s + 0.2*e + 0.1*d + 0.1*ed + 0.1*sim + 0.2*q
        flag_values = {col: row[col] for col in df.columns if "flag" in col}

        rows.append({
          "candidate_id": row['candidate_id'],
          "primary_role": row['primary_role'],
          "job_role": job['role'],
 
          "skill": s,
          "exp": e,
          "domain": d,
          "edu": ed,
          "sim": sim,
          "quality": q,

          **flag_values,   # unpack into key-value pairs

    "rule_score": rule_score
})
train_df = pd.DataFrame(rows)

# label

train_df['label'] = train_df.apply(
    lambda row: role_match_label(row['primary_role'], row['job_role']),
    axis=1
)
print(train_df['label'].value_counts(normalize=True))

train_df['rule_pred'] = (train_df['rule_score'] >= 0.5).astype(int)

print("\nRule-Based Baseline")
print("Accuracy:", accuracy_score(train_df['label'], train_df['rule_pred']))
print("Balanced Accuracy:", balanced_accuracy_score(train_df['label'], train_df['rule_pred']))
print("F1:", f1_score(train_df['label'], train_df['rule_pred']))
print("ROC-AUC:", roc_auc_score(train_df['label'], train_df['rule_score']))

# train test 
flag_cols = [col for col in train_df.columns if "flag" in col]

features = ["skill", "exp", "sim", "domain", "edu", "quality"] + flag_cols

joblib.dump(features, "feature_columns.pkl") #

gss = GroupShuffleSplit(test_size=0.2, random_state=42)
train_idx, test_idx = next(
    gss.split(train_df, groups=train_df['candidate_id']))

X_train = train_df.loc[train_idx, features]
y_train = train_df.loc[train_idx, 'label']

X_test  = train_df.loc[test_idx,  features]
y_test  = train_df.loc[test_idx,  'label']

ids = train_df['candidate_id']
roles = train_df['job_role']
# models
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)

rf.fit(X_train, y_train)
lr.fit(X_train, y_train)

print("Feature Importance:", rf.feature_importances_)

def evaluate(model, name):
    y_prob = model.predict_proba(X_test)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("F1:", f1)
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print(classification_report(y_test, y_pred, zero_division=0))

    return y_prob, y_pred


rf_prob, rf_pred = evaluate(rf, "Random Forest")
lr_prob, lr_pred = evaluate(lr, "Logistic Regression")
#selected model
final_model = rf
final_prob = rf_prob
final_pred = rf_pred
print("\nSelected final model: Random Forest")


train_df['ml_score'] = final_model.predict_proba(train_df[features])[:, 1]

train_df['final_score'] = (
    0.5 * train_df['rule_score'] +
    0.5 * train_df['ml_score']
)

hybrid_test = train_df.loc[test_idx].copy()

hybrid_test = train_df.loc[test_idx].copy()

hybrid_test['ml_score'] = final_model.predict_proba(
    hybrid_test[features]
)[:, 1]

hybrid_test['final_score'] = (
    0.5 * hybrid_test['rule_score'] +
    0.5 * hybrid_test['ml_score']
)

hybrid_test['hybrid_pred'] = (
    hybrid_test['final_score'] >= 0.5
).astype(int)

print("\nHybrid Model")

print("Accuracy:",
      accuracy_score(
          hybrid_test['label'],
          hybrid_test['hybrid_pred']
      ))

print("Balanced Accuracy:",
      balanced_accuracy_score(
          hybrid_test['label'],
          hybrid_test['hybrid_pred']
      ))

print("F1:",
      f1_score(
          hybrid_test['label'],
          hybrid_test['hybrid_pred']
      ))

print("ROC-AUC:",
      roc_auc_score(
          hybrid_test['label'],
          hybrid_test['final_score']
      ))

def explain(row):
    reasons = []

    if row['skill'] > 0.6:
        reasons.append("Strong skill match")

    if row['exp'] > 0.7:
        reasons.append("Good experience level")

    if row['sim'] > 0.5:
        reasons.append("Relevant project experience")

    if row['ml_experience_flag'] == 1:
        reasons.append("Has ML experience")

    if row['domain'] == 1:
        reasons.append("Relevant domain background")

    if row['quality'] > 0.75:
        reasons.append("Complete resume profile")

    return ", ".join(reasons) if reasons else "Balanced fit based on role score and resume quality"


train_df['explanation'] = train_df.apply(explain, axis=1)


final_output = train_df.sort_values(
    by=['job_role', 'final_score'],
    ascending=[True, False]
).copy()
final_output['role_rank'] = final_output.groupby('job_role').cumcount() + 1
shortlist_output = final_output[final_output['role_rank'] <= 5].copy()

print("\nTop 5 Candidates for Each Job Role:\n")
for job_role, group in shortlist_output.groupby('job_role', sort=False):
    print(f"\n---- Role: {job_role} ----\n")
    print(group[['role_rank','candidate_id','job_role','final_score','explanation']].to_string(index=False))

shortlist_output.to_csv("ml_shortlisted_candidates.csv", index=False)
final_output.to_csv("ml_scored_candidates.csv", index=False)

#vizualiztion
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ConfusionMatrixDisplay.from_predictions(y_test, final_pred)
    plt.savefig("confusion_matrix.png", bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, final_prob)
    plt.savefig("roc_curve.png", bbox_inches="tight")
    plt.close()
except Exception as exc:
    print(f"\nSkipping plots because matplotlib could not render them: {exc}")


joblib.dump(final_model, "final_model.pkl")
print("\nModel saved as final_model.pkl")

