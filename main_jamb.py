from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from openai import OpenAI
import os
import random

# -------------------- APP --------------------
app = FastAPI(title="JAMB AI API")

# -------------------- OPENAI --------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------- LOAD DATA --------------------
df = pd.read_csv("jamb_subjects_data.csv")

# -------------------- SUBJECT LIST --------------------
subjects_data = {
    "science": [
        "Physics", "Chemistry", "Biology", "Mathematics",
        "Further Mathematics", "Agricultural Science",
        "Computer Science", "Technical Drawing",
        "Health Education", "PHE"
    ],
    "arts": [
        "Literature in English", "Government", "History",
        "Fine Arts", "Music", "Theatre Arts",
        "CRS", "IRS", "English Language",
        "Hausa", "Arabic", "French"
    ],
    "social_science": [
        "Economics", "Geography", "Government",
        "Civic Education", "Commerce",
        "Financial Accounting", "Business Studies",
        "Marketing", "Insurance"
    ],
    "humanities": [
        "History", "Literature in English",
        "Philosophy", "Languages",
        "Religious Studies", "Cultural Studies"
    ]
}

# -------------------- SCHEMAS --------------------
class CourseRequest(BaseModel):
    course: str

class QuestionRequest(BaseModel):
    subject: str

# -------------------- FUNCTIONS --------------------
def text_similarity(a, b):
    a = set(a.lower().split())
    b = set(b.lower().split())
    if not a or not b:
        return 0
    return len(a & b) / len(a | b)


def get_jamb_subjects(course_name):
    best_score = 0
    best_subjects = None

    for _, row in df.iterrows():
        score = text_similarity(course_name, row["Course"])
        if score > best_score:
            best_score = score
            best_subjects = row["JAMB_Subjects"]

    if best_score >= 0.3:
        return best_subjects
    return None


def ai_generate_subjects(course):
    prompt = f"""
    You are an expert on Nigerian JAMB subject combinations.

    Provide the correct JAMB subject combination for {course}.

    Rules:
    - Always include Use of English
    - Be accurate
    - If unsure, say "Not available"

    Format:
    Subject1, Subject2, Subject3, Subject4
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


def career_suggestions(course):
    prompt = f"""
    A student wants to study {course} in Nigeria.

    List:
    - Career opportunities
    - Where they can work
    - Job roles

    Keep it simple and clear.
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    return response.choices[0].message.content


def generate_question(subject):
    random_seed = random.randint(1, 100000)

    prompt = f"""
    Create one UNIQUE JAMB-style multiple choice question for {subject}.

    Requirements:
    - Do NOT always start with "Which of the following"
    - Vary question styles (definition, calculation, theory, scenario)
    - Cover different topics within {subject}

    Random seed: {random_seed}

    Format strictly:
    Question: ...
    A. ...
    B. ...
    C. ...
    D. ...
    Answer: ...
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9
    )

    return response.choices[0].message.content


# -------------------- ROUTES --------------------

@app.get("/")
def home():
    return {"message": "JAMB AI API is running 🚀"}


@app.post("/predict")
def predict(req: CourseRequest):
    result = get_jamb_subjects(req.course)

    if result:
        subjects = result
        ai_used = False
    else:
        subjects = ai_generate_subjects(req.course)
        ai_used = True

    careers = career_suggestions(req.course)

    return {
        "course": req.course,
        "subjects": subjects,
        "ai_used": ai_used,
        "careers": careers
    }


@app.post("/question")
def get_question(req: QuestionRequest):
    question = generate_question(req.subject)

    return {
        "subject": req.subject,
        "question": question
    }


@app.get("/subjects")
def get_all_subjects():
    return subjects_data


@app.get("/subjects/{category}")
def get_subject_category(category: str):
    category = category.lower()

    if category in subjects_data:
        return {
            "category": category,
            "subjects": subjects_data[category]
        }

    return {"error": "Invalid category"}