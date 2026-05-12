# Resume-screening-and-role-matching-system
This project proposes a Hybrid Resume Screening and Role Matching  System using Natural Language Processing (NLP), rule-based ATS logic, and Machine  Learning. The system works entirely on pre-parsed structured CSV data, compares candidate  resumes with job requirements by interpreting skills, experience summaries, domain relevance,  ATS flags etc.

## 
Due to GitHub file size limitations, the trained model **(final_model.pkl)** file is hosted separately.
Download:
https://drive.google.com/file/d/1SO1KJL9yt17I_EkhlhVOId55CnropBCq/view?usp=drive_link
     
**The system combines:**

- Rule-Based ATS Filtering   -> rule_based_screening.py
- Hybrid ML training pipeline  -> hybrid_model.py
- Streamlit deployment application  -> app.py
- Reusable scoring and NLP utility functions -> utils.py                
- Trained Random Forest model -> final_model.pkl   
- Saved TF-IDF vectorizer  -> tfidf.pkl
- Feature ordering for prediction -> feature_columns.pkl

# Features

- Hybrid Rule-Based + ML Resume Screening
- TF-IDF and SBERT Semantic Matching
- Multi-Candidate Resume Ranking
- Domain-Based Filtering
- ATS Feature Engineering
- Role-Specific Candidate Indicators
- Streamlit-Based Interactive Dashboard
- CSV Resume Dataset Upload Support
- Synthetic Resume Dataset Support

# Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- Sentence Transformers
- Joblib
- NLP
- Random Forest Classifier

# Running the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```
