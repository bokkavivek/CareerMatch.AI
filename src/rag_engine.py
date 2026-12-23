from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DB_DIR = "career_coach_chroma_db"


class ATSAnalysis(BaseModel):
    ats_score: int = Field(description="Overall ATS compatibility score from 0 to 100")
    keyword_match_score: int = Field(description="Keyword overlap score from 0 to 100")
    formatting_score: int = Field(description="Resume clarity, structure, and impact score from 0 to 100")
    matched_keywords: List[str] = Field(description="Important JD skills/terms found in the resume")
    missing_keywords: List[str] = Field(description="Important JD skills/terms missing from the resume")
    summary_feedback: str = Field(description="Short overall assessment of how well the resume matches the JD")
    recommended_changes: List[str] = Field(description="Specific, actionable edits the user should make to improve the resume")
    rewritten_bullets: List[str] = Field(description="2-3 stronger, quantified bullet points tailored to the JD")
    suggested_job_titles: List[str] = Field(description="2-3 best-fit job or internship titles based on the resume")


def get_llm(model: str = "openai/gpt-oss-120b", temperature: float = 0.2):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Create a .env file and add your Groq API key.")
    return ChatGroq(model=model, temperature=temperature)


def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# -----------------------------
# Stage 1: Load Documents
# -----------------------------
def load_text_file(file_path: str, source_name: str, doc_type: str) -> List[Document]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": source_name, "doc_type": doc_type})]


def create_documents(resume_text: str, jd_text: str) -> List[Document]:
    return [
        Document(page_content=resume_text, metadata={"source": "uploaded_resume", "doc_type": "resume"}),
        Document(page_content=jd_text, metadata={"source": "uploaded_job_description", "doc_type": "job_description"}),
    ]


# -----------------------------
# Stage 2: Split Documents
# -----------------------------
def split_documents(docs: List[Document], chunk_size: int = 800, chunk_overlap: int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(docs)


# -----------------------------
# Stage 3 + 4: Embeddings + Vector DB
# -----------------------------
def build_vectorstore(chunks: List[Document]):
    """Build an in-memory Chroma vectorstore (avoids Windows WinError 32 file locks)."""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name="career_coach_rag",
    )
    return vectorstore


# -----------------------------
# Stage 5: Retrieve Context
# -----------------------------
def retrieve_context(vectorstore, query: str, k: int = 5) -> Tuple[str, List[Document]]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    context = "\n\n".join([f"SOURCE: {d.metadata}\nCONTENT:\n{d.page_content}" for d in docs])
    return context, docs


# -----------------------------
# Stage 6: Structured ATS Analysis
# -----------------------------
def analyze_ats_and_jd(resume_text: str, jd_text: str) -> ATSAnalysis:
    llm = get_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(ATSAnalysis, method="json_mode")

    resume_snippet = resume_text[:6000]
    jd_snippet = jd_text[:4000]

    prompt = f"""
You are an expert ATS (Applicant Tracking System) evaluator and technical recruiter.
Compare the candidate's resume against the target Job Description (JD).
Use ONLY the provided resume and JD text. Do not invent skills or experience.

Return ONLY a valid JSON object matching this exact schema (no markdown, no extra commentary):
{{
  "ats_score": <int 0-100>,
  "keyword_match_score": <int 0-100>,
  "formatting_score": <int 0-100>,
  "matched_keywords": ["string", ...],
  "missing_keywords": ["string", ...],
  "summary_feedback": "string",
  "recommended_changes": ["string", ...],
  "rewritten_bullets": ["string", ...],
  "suggested_job_titles": ["string", ...]
}}

--- RESUME ---
{resume_snippet}

--- JOB DESCRIPTION ---
{jd_snippet}
"""
    return structured_llm.invoke(prompt)

# -----------------------------
# Stage 7: Generate RAG Answer
# -----------------------------
def run_career_coach(vectorstore, resume_text: str, jd_text: str, question: str):
    llm = get_llm()

    retrieval_query = f"""
    Resume content and job description content relevant to this career coaching question:
    {question}
    """

    context, source_docs = retrieve_context(vectorstore, retrieval_query, k=6)

    prompt = ChatPromptTemplate.from_template("""
You are an expert AI Career Coach for students, freshers and working professionals.
Use ONLY the given context from the resume and job description.
Do not invent skills, experience or job requirements.

CONTEXT:
{context}

USER QUESTION:
{question}

Give a clear, practical answer with these sections when relevant:
1. Current Match Summary
2. Strengths
3. Missing Skills / Gaps
4. Recommended Improvements
5. Suggested Projects
6. Interview Preparation Tips

Keep the answer simple, actionable and beginner-friendly.
""")

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, source_docs


def generate_complete_report(vectorstore, resume_text: str, jd_text: str):
    question = """
    Analyze this resume against this job description. Provide ATS-style score, skill match, missing skills,
    resume improvement suggestions, project suggestions, and interview questions.
    """
    return run_career_coach(vectorstore, resume_text, jd_text, question)