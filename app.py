from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from src.file_utils import read_uploaded_file
from src.rag_engine import (
    create_documents,
    split_documents,
    build_vectorstore,
    analyze_ats_and_jd,
    run_career_coach,
    generate_complete_report,
)
from src.job_recommender import fetch_live_jobs

load_dotenv()

st.set_page_config(
    page_title="CareerMatch AI - ATS, RAG & Live Jobs",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 40px; font-weight: 800; margin-bottom: 0px;}
    .subtitle {font-size: 17px; color: #666; margin-bottom: 20px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🎯 CareerMatch AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload Resume + JD → ATS Score & Tailored Edits → RAG Career Coach → Live Jobs & Internships</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ RAG Settings")
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, 50)
    st.divider()
    st.header("🔎 Live Job Preferences")
    preferred_location = st.text_input("Location", value="Hyderabad, India")
    job_type = st.selectbox("Opportunity Type", ["internship", "full-time", "entry-level"])
    max_jobs = st.slider("Max live listings", 4, 12, 8)
    st.divider()
    st.markdown("### Pipeline Stages")
    st.markdown("1. Load Resume & JD")
    st.markdown("2. Score ATS & Extract Keywords")
    st.markdown("3. Chunk & Embed → ChromaDB")
    st.markdown("4. Fetch Live Recruitment Links")
    st.markdown("5. Interactive RAG Career Coach")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Resume")
    resume_file = st.file_uploader("Upload resume (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="resume")
    resume_text_input = st.text_area("Or paste resume text", height=200, key="resume_text")

with col2:
    st.subheader("💼 Upload Job Description")
    jd_file = st.file_uploader("Upload JD (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="jd")
    jd_text_input = st.text_area("Or paste job description", height=200, key="jd_text")

resume_text = read_uploaded_file(resume_file) if resume_file else resume_text_input
jd_text = read_uploaded_file(jd_file) if jd_file else jd_text_input

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "ats_result" not in st.session_state:
    st.session_state.ats_result = None
if "live_jobs" not in st.session_state:
    st.session_state.live_jobs = []

st.divider()

if st.button("🚀 Analyze Resume, Compute ATS Score & Build RAG Index", type="primary", use_container_width=True):
    if not resume_text.strip() or not jd_text.strip():
        st.error("Please upload or paste both Resume and Job Description.")
    else:
        with st.spinner("1/3 Scoring ATS match & generating tailored suggestions..."):
            ats_result = analyze_ats_and_jd(resume_text, jd_text)
            st.session_state.ats_result = ats_result

        with st.spinner("2/3 Building ChromaDB RAG index..."):
            docs = create_documents(resume_text, jd_text)
            chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            vectorstore = build_vectorstore(chunks)
            st.session_state.vectorstore = vectorstore
            st.session_state.chunks = chunks

        with st.spinner("3/3 Searching live jobs & internships for your profile..."):
            try:
                st.session_state.live_jobs = fetch_live_jobs(
                    role_titles=ats_result.suggested_job_titles,
                    location=preferred_location,
                    job_type=job_type,
                    max_results=max_jobs,
                )
            except Exception as e:
                st.session_state.live_jobs = []
                st.warning(f"Live job search skipped: {e}")

        st.success("Analysis complete! Explore the tabs below.")

# -----------------------------
# Results Tabs
# -----------------------------
if st.session_state.vectorstore and st.session_state.ats_result:
    tab_ats, tab_jobs, tab_rag = st.tabs([
        "📊 ATS Score & Suggestions",
        "🚀 Live Jobs & Internships",
        "🤖 RAG Career Coach",
    ])

    ats = st.session_state.ats_result

    # --- Tab 1: ATS Score & Edits ---
    with tab_ats:
        st.subheader("ATS Compatibility Breakdown")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall ATS Score", f"{ats.ats_score}/100")
        m2.metric("Keyword Match", f"{ats.keyword_match_score}/100")
        m3.metric("Formatting & Impact", f"{ats.formatting_score}/100")
        m4.metric("RAG Chunks Indexed", len(st.session_state.chunks))

        st.progress(min(max(ats.ats_score, 0), 100) / 100)
        st.info(ats.summary_feedback)

        k1, k2 = st.columns(2)
        with k1:
            st.markdown("#### ✅ Matched Keywords")
            st.write(", ".join(ats.matched_keywords) if ats.matched_keywords else "None detected")
        with k2:
            st.markdown("#### ⚠️ Missing Keywords")
            st.write(", ".join(ats.missing_keywords) if ats.missing_keywords else "None missing")

        st.markdown("#### 🛠️ Recommended Changes to Your Resume")
        for idx, change in enumerate(ats.recommended_changes, start=1):
            st.markdown(f"**{idx}.** {change}")

        if ats.rewritten_bullets:
            st.markdown("#### ✨ Suggested Bullet Point Rewrites")
            for bullet in ats.rewritten_bullets:
                st.markdown(f"- {bullet}")

    # --- Tab 2: Live Jobs & Internships ---
    with tab_jobs:
        st.subheader(f"Live {job_type.title()} Openings ({preferred_location})")
        if ats.suggested_job_titles:
            st.caption("Target roles detected from your resume: " + ", ".join(ats.suggested_job_titles))

        jobs = st.session_state.live_jobs
        if not jobs:
            st.info(
                "No live listings loaded. Check that `TAVILY_API_KEY` is set in `.env`, "
                "or broaden your location/opportunity type in the sidebar."
            )
        else:
            for job in jobs:
                with st.container(border=True):
                    c_info, c_btn = st.columns([4, 1])
                    with c_info:
                        st.markdown(f"**{job['title']}**")
                        st.caption(f"Source: {job.get('source', 'Direct Link')}  •  {job['snippet']}")
                    with c_btn:
                        st.link_button("Apply →", job["url"], use_container_width=True)

        if st.button("🔄 Refresh Live Jobs"):
            with st.spinner("Refreshing live recruitment links..."):
                try:
                    st.session_state.live_jobs = fetch_live_jobs(
                        role_titles=ats.suggested_job_titles,
                        location=preferred_location,
                        job_type=job_type,
                        max_results=max_jobs,
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not refresh jobs: {e}")

    # --- Tab 3: RAG Career Coach ---
    with tab_rag:
        st.markdown("### Ask Career Questions (Powered by ChromaDB + Groq)")
        quick_questions = [
            "How well does this resume match the job description?",
            "What are the missing skills for this role?",
            "How can I improve this resume?",
            "Suggest 3 projects to become suitable for this role.",
            "Generate interview questions based on the skill gaps.",
        ]

        selected = st.selectbox("Choose a question", quick_questions)
        custom_question = st.text_input("Or ask your own question")
        final_question = custom_question if custom_question else selected

        if st.button("🤖 Get Career Coach Answer"):
            with st.spinner("Retrieving context and generating answer..."):
                answer, sources = run_career_coach(
                    st.session_state.vectorstore,
                    resume_text,
                    jd_text,
                    final_question,
                )

            st.markdown("## 🎯 Career Coach Response")
            st.write(answer)

            with st.expander("🔍 Retrieved Context Used by RAG"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"#### Source Chunk {i}")
                    st.caption(str(doc.metadata))
                    st.write(doc.page_content[:1200])

        st.divider()

        if st.button("📊 Generate Complete Career Report"):
            with st.spinner("Generating complete RAG-based career report..."):
                report, sources = generate_complete_report(
                    st.session_state.vectorstore,
                    resume_text,
                    jd_text,
                )
            st.markdown("## 📊 Complete Career Report")
            st.write(report)

else:
    st.info("Upload/paste Resume and Job Description, then click 'Analyze Resume, Compute ATS Score & Build RAG Index'.")