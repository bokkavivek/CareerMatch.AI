import os
from typing import List
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq


class ATSAnalysis(BaseModel):
    ats_score: int = Field(description="Overall ATS match score from 0 to 100")
    keyword_match_score: int = Field(description="Keyword overlap score from 0 to 100")
    formatting_score: int = Field(description="Resume structure/clarity score from 0 to 100")
    matched_keywords: List[str] = Field(description="Important JD skills/terms found in the resume")
    missing_keywords: List[str] = Field(description="Important JD skills/terms missing from the resume")
    summary_feedback: str = Field(description="Brief overall evaluation")
    recommended_changes: List[str] = Field(description="Specific actionable edits to improve the resume for this JD")
    rewritten_bullets: List[str] = Field(description="2-3 stronger, quantified bullet points tailored to the JD")
    suggested_job_titles: List[str] = Field(description="2-3 job or internship titles to search for based on the resume")


def analyze_resume_and_jd(resume_text: str, jd_text: str) -> ATSAnalysis:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY"),
    )
    structured_llm = llm.with_structured_output(ATSAnalysis)

    prompt = f"""
You are an expert ATS (Applicant Tracking System) analyzer and technical recruiter.
Compare the candidate's resume against the target Job Description (JD).

Score the resume strictly and realistically:
1. Overall ATS Score (0-100)
2. Keyword Match Score (0-100)
3. Formatting & Impact Score (0-100)
4. Exact matched keywords and critical missing keywords from the JD.
5. Specific, actionable changes the user should make to their resume.
6. 2-3 rewritten bullet points using strong action verbs and measurable impact.
7. 2-3 best-fit job/internship titles for this candidate's background.

--- RESUME ---
{resume_text}

--- JOB DESCRIPTION ---
{jd_text}
"""
    return structured_llm.invoke(prompt)