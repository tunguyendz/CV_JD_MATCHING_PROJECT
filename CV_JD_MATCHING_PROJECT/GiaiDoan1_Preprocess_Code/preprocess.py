import os
import re
import pandas as pd

# ==============================
# CONFIG
# ==============================
MAX_SAMPLE = 200

CV_DIR = "data/cvs"
JD_DIR = "data/jds"

SKILLS_LIST = [
    "python", "java", "sql", "react", "django",
    "docker", "node", "nodejs", "spring",
    "kubernetes", "aws", "html", "css", "javascript"
]

# ==============================
# FUNCTIONS
# ==============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\.\+\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_skills(text):
    """
    Trích xuất kỹ năng dựa trên danh sách từ khóa.
    Nếu không tìm thấy → Not Specified
    """
    found = set()
    for skill in SKILLS_LIST:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text):
            found.add(skill)

    return list(found) if found else ["Not Specified"]

def extract_experience(text):
    """
    Trích xuất số năm kinh nghiệm từ CV.
    Nếu là junior / intern / fresher → gán 1 năm.
    """
    patterns = [
        r"(\d+)\s*\+?\s*years?",
        r"(\d+)\s*\+?\s*yrs?",
        r"over\s+(\d+)\s+years?",
        r"more\s+than\s+(\d+)\s+years?"
    ]

    for p in patterns:
        match = re.search(p, text)
        if match:
            return int(match.group(1))

    if re.search(r"junior|intern|fresher|entry", text):
        return 1

    return 0

def extract_education(text):
    if re.search(r"master|msc|mba", text):
        return "Master"
    elif re.search(r"bachelor|bsc|undergraduate", text):
        return "Bachelor"
    else:
        return "Other"

def keyword_matching(cv_text, jd_text):
    cv_words = set(cv_text.split())
    jd_words = set(jd_text.split())
    return len(cv_words & jd_words) / len(jd_words) if jd_words else 0

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# ==============================
# LOAD FILE LIST
# ==============================
cv_files = sorted(os.listdir(CV_DIR))[:MAX_SAMPLE]
jd_files = sorted(os.listdir(JD_DIR))[:MAX_SAMPLE]

results = []

# ==============================
# MAIN LOOP
# ==============================
for i in range(min(len(cv_files), len(jd_files))):
    cv_path = os.path.join(CV_DIR, cv_files[i])
    jd_path = os.path.join(JD_DIR, jd_files[i])

    cv_clean = clean_text(read_file(cv_path))
    jd_clean = clean_text(read_file(jd_path))

    skills = extract_skills(cv_clean)
    experience = extract_experience(cv_clean)
    education = extract_education(cv_clean)
    keyword_score = keyword_matching(cv_clean, jd_clean)

    ats_score = 0.6 * keyword_score + 0.4 * (len(skills) / 10)
    formatting_status = 1 if ("skills" in cv_clean and "experience" in cv_clean) else 0

    results.append({
        "CV_File": cv_files[i],
        "JD_File": jd_files[i],
        "Extracted_Skills": ", ".join(skills),
        "Experience_Years": experience,
        "Education_Level": education,
        "Keyword_Match_Score": round(keyword_score, 3),
        "ATS_Score": round(ats_score * 100, 1),
        "Formatting_OK": "Yes" if formatting_status else "No"
    })

# ==============================
# SAVE RESULT
# ==============================
df = pd.DataFrame(results)

df.sort_values(by="ATS_Score", ascending=False, inplace=True)
df.reset_index(drop=True, inplace=True)
df.insert(0, "Rank", range(1, len(df) + 1))

df.to_csv("processed_data.csv", index=False)

print("===================================")
print(f"✅ DONE: Processed {len(df)} CV–JD pairs")
print("Top 5 results:")
print(df.head())
print("===================================")
# ==============================
# EXPORT TO EXCEL
# ==============================
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

excel_path = "processed_data.xlsx"

# Ghi file Excel
df.to_excel(excel_path, index=False, sheet_name="ATS_Result")

# Format Excel
wb = load_workbook(excel_path)
ws = wb.active

# Header in đậm + căn giữa
for cell in ws[1]:
    cell.font = Font(bold=True)
    cell.alignment = Alignment(horizontal="center")

# Auto filter
ws.auto_filter.ref = ws.dimensions

# Auto chỉnh độ rộng cột
for col in ws.columns:
    max_length = 0
    col_letter = get_column_letter(col[0].column)
    for cell in col:
        if cell.value:
            max_length = max(max_length, len(str(cell.value)))
    ws.column_dimensions[col_letter].width = max_length + 3

wb.save(excel_path)

print("📊 Excel file updated: processed_data.xlsx")

