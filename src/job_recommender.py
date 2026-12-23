from __future__ import annotations

import os
import re
from typing import Dict, List

from tavily import TavilyClient


# Domains/paths that point strictly to a SINGLE job/internship posting
ALLOWED_SINGLE_JOB_PATTERNS = (
    # Direct company ATS systems (highest signal, lowest noise)
    "boards.greenhouse.io/",
    "job-boards.greenhouse.io/",
    "jobs.lever.co/",
    "jobs.ashbyhq.com/",
    "myworkdayjobs.com/",
    "smartrecruiters.com/",
    # High-signal startup & niche Indian tech portals
    "workatastartup.com/jobs/",
    "wellfound.com/jobs/",
    "cutshort.io/job/",
    "instahyre.com/job-",
    "hirist.tech/j/",
    "interndoor.com/",
    "unstop.com/internships/",
    "unstop.com/jobs/",
    # Single-job pages ONLY on LinkedIn and Indeed
    "linkedin.com/jobs/view/",
    "indeed.com/viewjob",
)

# Skip generic listing / search-result pages (e.g., "40+ jobs", "30 Open Roles")
BULK_TITLE_PATTERNS = (
    r"\b\d+\+?\s+(open roles|jobs|internships|vacancies|new)\b",
    r"\bopen roles\b",
    r"\bfind\s+\d+\b",
    r"\bjobs in\b",
    r"\binternships in\b",
    r"\btop\s+\d+\b",
)


def _is_single_job_posting(title: str, url: str) -> bool:
    u = url.lower()
    t = title.lower()

    # Reject bulk/category titles
    for pattern in BULK_TITLE_PATTERNS:
        if re.search(pattern, t):
            return False

    # Reject LinkedIn search/category pages
    if "linkedin.com" in u and "/jobs/view/" not in u:
        return False

    # Reject Indeed search/category pages
    if "indeed.com" in u and "/viewjob" not in u:
        return False

    return any(pat in u for pat in ALLOWED_SINGLE_JOB_PATTERNS)


def _matches_location(city: str, title: str, url: str, content: str) -> bool:
    """Strictly ensure the requested location appears in the job posting."""
    city_lower = city.strip().lower()
    if not city_lower:
        return True

    combined = f"{title} {url} {content}".lower()

    aliases = {
        "hyderabad": ("hyderabad", "secunderabad", "telangana"),
        "bengaluru": ("bengaluru", "bangalore"),
        "bangalore": ("bangalore", "bengaluru"),
        "mumbai": ("mumbai", "navi mumbai"),
        "delhi": ("delhi", "new delhi", "ncr", "gurgaon", "gurugram", "noida"),
    }
    valid_terms = aliases.get(city_lower, (city_lower,))
    return any(term in combined for term in valid_terms)


def _extract_source_label(url: str) -> str:
    u = url.lower()
    if "greenhouse.io" in u:
        return "Greenhouse (Direct ATS)"
    if "lever.co" in u:
        return "Lever (Direct ATS)"
    if "ashbyhq.com" in u:
        return "Ashby (Direct ATS)"
    if "workatastartup.com" in u:
        return "YC Work at a Startup"
    if "wellfound.com" in u:
        return "Wellfound"
    if "cutshort.io" in u:
        return "Cutshort"
    if "instahyre.com" in u:
        return "Instahyre"
    if "hirist.tech" in u:
        return "Hirist"
    if "interndoor.com" in u:
        return "InternDoor"
    if "unstop.com" in u:
        return "Unstop"
    if "linkedin.com" in u:
        return "LinkedIn (Single Job)"
    if "indeed.com" in u:
        return "Indeed (Single Job)"
    return "Direct Career Page"


def fetch_live_jobs(
    role_titles: List[str],
    location: str = "Hyderabad, India",
    job_type: str = "internship",
    max_results: int = 8,
) -> List[Dict[str, str]]:
    """Fetch individual live internships/jobs strictly in the specified location."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing from your .env file.")

    client = TavilyClient(api_key=api_key)
    primary_role = role_titles[0] if role_titles else "Generative AI Intern"
    secondary_role = role_titles[1] if len(role_titles) > 1 else "AI Intern"
    city = location.split(",")[0].strip()

    queries = [
        # 1. Direct ATS boards
        (
            f'"{city}" ("{primary_role}" OR "{secondary_role}") {job_type} '
            f'(site:boards.greenhouse.io OR site:job-boards.greenhouse.io OR '
            f'site:jobs.lever.co OR site:jobs.ashbyhq.com OR site:myworkdayjobs.com OR '
            f'site:smartrecruiters.com)'
        ),
        # 2. Low-competition startup & niche Indian tech portals
        (
            f'"{city}" ("{primary_role}" OR "{secondary_role}") {job_type} '
            f'(site:workatastartup.com/jobs OR site:wellfound.com/jobs OR '
            f'site:cutshort.io/job OR site:instahyre.com OR site:hirist.tech/j OR '
            f'site:interndoor.com OR site:unstop.com/internships)'
        ),
        # 3. Single-posting LinkedIn & Indeed ONLY
        (
            f'"{city}" ("{primary_role}" OR "{secondary_role}") {job_type} '
            f'(site:linkedin.com/jobs/view OR site:in.indeed.com/viewjob OR site:indeed.com/viewjob)'
        ),
    ]

    jobs: List[Dict[str, str]] = []
    seen_urls = set()

    for query in queries:
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results * 3,
            include_raw_content=False,
        )

        for item in response.get("results", []):
            url = item.get("url", "").strip()
            title = item.get("title", "Open Role").strip()
            content = item.get("content", "").strip()

            if not url or url in seen_urls:
                continue
            if not _is_single_job_posting(title, url):
                continue
            if not _matches_location(city, title, url, content):
                continue

            seen_urls.add(url)
            snippet = content[:200] + "..." if len(content) > 200 else content

            jobs.append(
                {
                    "title": title,
                    "url": url,
                    "source": _extract_source_label(url),
                    "snippet": snippet,
                }
            )

            if len(jobs) >= max_results:
                return jobs

    return jobs