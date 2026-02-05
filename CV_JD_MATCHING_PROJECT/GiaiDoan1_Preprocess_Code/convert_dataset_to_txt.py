import pandas as pd
import os

# ==============================
# 1. KHAI BÁO ĐƯỜNG DẪN DATASET
# ==============================
# Hai file CSV nằm cùng thư mục với file code
RESUME_PATH = "Resume.csv"
JOB_PATH = "JobsDataset.csv"

# ==============================
# 2. LOAD DỮ LIỆU
# ==============================
print("Loading Resume.csv ...")
resume_df = pd.read_csv(
    RESUME_PATH,
    encoding="utf-8",
    on_bad_lines="skip",
    low_memory=False
)

print("Loading JobsDataset.csv ...")
job_df = pd.read_csv(
    JOB_PATH,
    encoding="utf-8",
    on_bad_lines="skip",
    low_memory=False
)

# ==============================
# 3. KIỂM TRA CỘT CẦN THIẾT
# ==============================
if "Resume_str" not in resume_df.columns:
    raise ValueError("❌ Không tìm thấy cột 'Resume_str' trong Resume.csv")

if "Description" not in job_df.columns:
    raise ValueError("❌ Không tìm thấy cột 'Description' trong JobsDataset.csv")

# ==============================
# 4. TẠO THƯ MỤC OUTPUT
# ==============================
CV_DIR = "data/cvs"
JD_DIR = "data/jds"

os.makedirs(CV_DIR, exist_ok=True)
os.makedirs(JD_DIR, exist_ok=True)

# ==============================
# 5. RESUME → FILE TXT
# ==============================
print("Converting Resume to TXT ...")
resume_count = 0
for i, text in enumerate(resume_df["Resume_str"].dropna(), start=1):
    with open(f"{CV_DIR}/cv_{i:05}.txt", "w", encoding="utf-8") as f:
        f.write(str(text))
    resume_count += 1

# ==============================
# 6. JOB DESCRIPTION → FILE TXT
# ==============================
print("Converting Job Description to TXT ...")
job_count = 0
for i, text in enumerate(job_df["Description"].dropna(), start=1):
    with open(f"{JD_DIR}/jd_{i:05}.txt", "w", encoding="utf-8") as f:
        f.write(str(text))
    job_count += 1

# ==============================
# 7. HOÀN THÀNH
# ==============================
print("===================================")
print(" DONE: Converted dataset to TXT")
print(f" Total resumes: {resume_count}")
print(f" Total job descriptions: {job_count}")
print("===================================")
