import os
import re
import pandas as pd

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

SKILLS_LIST = ["python", "java", "sql", "react", "django", "docker", "nodejs"]

def extract_skills(text):
    return [s for s in SKILLS_LIST if s in text]

def extract_experience(text):
    match = re.search(r"(\d+)\s+year", text)
    return int(match.group(1)) if match else 0

def extract_education(text):
    if "master" in text:
        return 3
    elif "bachelor" in text:
        return 2
    else:
        return 1

def keyword_matching(cv_text, jd_text):
    cv_words = set(cv_text.split())
    jd_words = set(jd_text.split())
    return len(cv_words & jd_words) / len(jd_words) if jd_words else 0

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

cv_raw = read_file("data/cvs/cv_001.txt")
jd_raw = read_file("data/jds/jd_001.txt")

cv_clean = clean_text(cv_raw)
jd_clean = clean_text(jd_raw)

skills = extract_skills(cv_clean)
experience = extract_experience(cv_clean)
education = extract_education(cv_clean)
keyword_score = keyword_matching(cv_clean, jd_clean)

ats_score = 0.5 * keyword_score + 0.5 * (len(skills) / 10)
formatting_status = 1 if ("skills" in cv_clean and "experience" in cv_clean) else 0

data = {
    "cv_id": ["CV_0001"],
    "skill_entities": [",".join(skills)],
    "experience_years": [experience],
    "education_level": [education],
    "keyword_matching": [round(keyword_score, 3)],
    "ats_score": [round(ats_score, 3)],
    "formatting_status": [formatting_status]
}

df = pd.DataFrame(data)
df.to_csv("processed_data.csv", index=False)

print("DONE")
print(df)
