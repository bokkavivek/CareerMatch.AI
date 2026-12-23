# 🎯 CareerMatch AI

> **Live Demo:** [🚀 Open CareerMatch AI](https://your-deploy-link-here.com) *(replace with your Streamlit Community Cloud / Render URL)*

An end-to-end **ATS Resume Analyzer, RAG Career Coach & Live Job/Internship Recommender** built with **LangChain**, **Groq (`openai/gpt-oss-120b`)**, **ChromaDB (in-memory)**, **HuggingFace Embeddings**, **Tavily Search**, and **Streamlit**.

Upload your Resume and a target Job Description (`.pdf`, `.docx`, or `.txt`) to get a structured ATS compatibility score, actionable keyword & bullet rewrites, an interactive RAG-powered career coach, and **strictly location-filtered, single-posting job/internship links** from direct company ATS portals and niche startup boards.

---

## ✨ Key Features

### 📊 1. Structured ATS Score & Resume Optimization
- Computes **Overall ATS Compatibility**, **Keyword Match**, and **Formatting & Impact** scores (0–100).
- Extracts **matched** and **missing** JD keywords directly from your uploaded resume and job description.
- Generates **actionable resume edits** and **quantified bullet-point rewrites** tailored to the target role.
- Detects **best-fit target role titles** to power the live job recommender.
- Uses Groq's **`json_mode`** (`with_structured_output(ATSAnalysis, method="json_mode")`) to guarantee valid Pydantic JSON output without tool-calling failures.

### 🚀 2. Live Low-Competition Job & Internship Recommender
- Powered by the **Tavily Search API** with strict filtering logic.
- **Direct Single-Posting Links Only:** Blocks bulk search/category pages (e.g., *"40+ open roles"* or *"108 internships"*) so every **Apply →** button redirects directly to a single role.
- **Prioritizes High-Signal, Lower-Competition Boards:**
  - **Direct ATS Portals:** Greenhouse (`boards.greenhouse.io`), Lever (`jobs.lever.co`), Ashby (`jobs.ashbyhq.com`), Workday, SmartRecruiters
  - **Startup & Niche Indian Tech Portals:** YC Work at a Startup, Wellfound, Cutshort, Instahyre, Hirist, InternDoor, Unstop
  - **Single-Job Links Only:** LinkedIn (`/jobs/view/`) and Indeed (`/viewjob`)
- **Strict Location Filtering:** Enforces exact location matching across the posting's title, URL, and snippet so results stay locked to the user's chosen city (e.g., Hyderabad).
- Displays **Source Badges** on every listing card so candidates know exactly where the role is hosted.

### 🤖 3. Interactive RAG Career Coach
- Builds a session-based **Retrieval-Augmented Generation (RAG)** index from both the uploaded Resume and JD.
- Answer targeted questions or ask custom queries (skill gaps, interview questions, resume improvements, project ideas).
- **Grounded & Transparent:** Uses low LLM temperature (`0.2`) and strict prompt grounding, with an expandable **"Retrieved Context Used by RAG"** viewer showing the exact source chunks and metadata.
- Generates a **Complete Career Report** on demand.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Uploads Resume & JD<br/>.pdf / .docx / .txt] --> B[src/file_utils.py<br/>Text Extraction + Temp File Cleanup]
    B --> C[LangChain Orchestration]

    subgraph Tab1 [Tab 1: ATS Analyzer]
        C --> D[analyze_ats_and_jd<br/>Groq openai/gpt-oss-120b<br/>json_mode + Pydantic]
        D --> E[ATS Scores, Missing Keywords,<br/>Bullet Rewrites & Target Roles]
    end

    subgraph Tab2 [Tab 2: Live Job Recommender]
        E --> F[src/job_recommender.py<br/>Tavily Advanced Search]
        F --> G[Strict Filter:<br/>Single Job URLs + Exact City Match]
        G --> H[Direct ATS, Startup Boards,<br/>LinkedIn/Indeed Single Jobs]
    end

    subgraph Tab3 [Tab 3: RAG Career Coach]
        C --> I[RecursiveCharacterTextSplitter<br/>chunk_size=800, overlap=150]
        I --> J[HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2]
        J --> K[(In-Memory ChromaDB<br/>career_coach_rag)]
        K --> L[Top-K Retriever k=6]
        L --> M[ChatPromptTemplate + Groq LLM<br/>LCEL Pipeline]
        M --> N[Grounded Coach Answer &<br/>Complete Career Report]
    end

## 🏆 Project Highlights

- **Built CareerMatch AI**, a 3-tab Streamlit application combining **LangChain**, **Groq (`openai/gpt-oss-120b`)**, **ChromaDB**, and **Tavily** to score resume-JD compatibility, deliver grounded RAG career coaching, and surface direct job/internship links.
- **Engineered structured ATS scoring** using Pydantic and `json_mode` (resolving Groq `tool_use_failed` errors) to output match scores, missing keywords, quantified bullet rewrites, and target role titles in **~1.5–4 seconds**.
- **Designed a privacy-first RAG pipeline** with `RecursiveCharacterTextSplitter` (800/150 configurable chunks), local `all-MiniLM-L6-v2` embeddings, and **in-memory ChromaDB**, eliminating Windows `WinError 32` file-lock errors and keeping user resume data strictly in session RAM.
- **Implemented a strict-location, low-competition job recommender** targeting direct ATS portals (Greenhouse, Lever, Ashby), startup boards (YC, Wellfound, Cutshort), and single-posting LinkedIn/Indeed URLs while filtering out bulk category pages.