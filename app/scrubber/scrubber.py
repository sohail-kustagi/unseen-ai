"""Two-stage deterministic Blind PII & College Pedigree Scrubber + Zero-Leak Quarantine Gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import fitz  # PyMuPDF

from app.schemas import BlindClaimsPayload, BlindProjectClaim, RoleTrack
from app.scrubber.gazetteer import (
    ALL_SKILLS_SORTED,
    COMPLEXITY_KEYWORDS,
    DEGREE_REGEX,
    INSTITUTION_REGEXES,
    LOCATION_REGEX,
    SKILL_TAXONOMY,
)

SCRUBBER_VERSION = "blind-scrubber-v1.0"


class QuarantineLeakError(RuntimeError):
    """Raised when forbidden PII or institution tokens survive post-scrubbing validation."""


@dataclass
class ScrubResult:
    scrubbed_text: str
    extracted_skills: list[str]
    primary_track: RoleTrack
    claims: BlindClaimsPayload
    redacted_entity_count: int
    embedding_text: str
    forbidden_tokens_checked: list[str] = field(default_factory=list)


# Contact & identifier patterns
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)\d{3,5}[\s.-]?\d{4}\b")
URL_RE = re.compile(
    r"(?i)(?:https?://)?(?:www\.)?(?:github|linkedin|gitlab|leetcode|codeforces|codechef|hackerrank|kaggle|medium|twitter|x)\.(?:com|io|in|org)/[^\s,;)|>]+|"
    r"https?://[^\s,;)|>]+|mailto:[^\s,;)|>]+"
)
PINCODE_RE = re.compile(r"\b(?:PIN|Pin|Postal|ZIP)[:\s-]*\d{5,6}\b|\b[1-9]\d{5}\b")
GRADE_RE = re.compile(
    r"(?i)\b(?:CGPA|GPA|CPI|SGPA)\s*[:=-]?\s*\d{1,2}(?:\.\d{1,2})?(?:\s*/\s*(?:10(?:\.0)?|4(?:\.0)?))?|"
    r"\b\d{1,2}\.\d{1,2}\s*/\s*(?:10(?:\.0)?|4(?:\.0)?)\b|"
    r"\b(?:percentage|percent|aggregate|score)\s*[:=-]?\s*\d{2}(?:\.\d{1,2})?\s*%?"
)
RANK_RE = re.compile(r"(?i)\b(?:AIR\s*\d+|JEE\s*(?:Main|Advanced)|GATE\s*(?:AIR|Rank)\s*\d+|rank\s*#?\s*\d+)\b")
SECTION_HEADER_RE = re.compile(
    r"^\s*(?:SUMMARY|OBJECTIVE|PROFILE|EDUCATION|ACADEMICS|SKILLS|TECHNICAL SKILLS|PROJECTS|"
    r"EXPERIENCE|WORK EXPERIENCE|INTERNSHIPS|CERTIFICATIONS|ACHIEVEMENTS|AWARDS|PUBLICATIONS|LANGUAGES)\s*:?\s*$",
    re.IGNORECASE,
)
EDUCATION_HEADER_RE = re.compile(r"^\s*(?:EDUCATION|ACADEMICS|ACADEMIC BACKGROUND|QUALIFICATIONS)\s*:?\s*$", re.IGNORECASE)
PROJECT_HEADER_RE = re.compile(r"^\s*(?:PROJECTS|KEY PROJECTS|TECHNICAL PROJECTS|EXPERIENCE|WORK EXPERIENCE|INTERNSHIPS)\s*:?\s*$", re.IGNORECASE)
HEADER_STOP_RE = re.compile(r"^\s*(?:[A-Z][A-Z\s&/]{2,28})\s*:?\s*$")


def extract_text_from_upload(raw_bytes: bytes, filename: str) -> str:
    """Extract plain text from PDF (stripping metadata & link annotations) or UTF-8 text files."""
    lower = filename.lower()
    if lower.endswith(".pdf") or raw_bytes[:4] == b"%PDF":
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        try:
            pages: list[str] = []
            for page in doc:
                # Explicitly ignore doc.metadata (author/title/creator) and page links (mailto/linkedin/github)
                pages.append(page.get_text("text"))
            return "\n".join(pages)
        finally:
            doc.close()
    return raw_bytes.decode("utf-8", errors="ignore")


def _detect_header_name_tokens(raw_text: str) -> list[str]:
    """Identify likely candidate full-name strings from top header lines before section headings."""
    tokens: list[str] = []
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    for line in lines[:5]:
        if SECTION_HEADER_RE.match(line):
            break
        # Strip inline contact tokens before checking if line looks like a person's name
        cleaned = EMAIL_RE.sub("", line)
        cleaned = PHONE_RE.sub("", cleaned)
        cleaned = URL_RE.sub("", cleaned)
        cleaned = re.sub(r"[|•·,/]+", " ", cleaned).strip()
        if not cleaned:
            continue
        words = cleaned.split()
        # Typical human name line: 2 to 4 alphabetic words, no skill/section punctuation
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z][A-Za-z.'-]{1,20}", w) for w in words):
            candidate_phrase = " ".join(words)
            if candidate_phrase.lower() not in {"backend developer", "software engineer", "frontend developer", "data engineer", "resume curriculum"}:
                tokens.append(candidate_phrase)
                for w in words:
                    if len(w) >= 3 and w.lower() not in {"engineer", "developer", "resume", "senior", "junior"}:
                        tokens.append(w)
    return list(dict.fromkeys(tokens))


def _strip_education_section(text: str) -> tuple[str, int]:
    """Remove university/degree entries inside the EDUCATION section to erase institutional pedigree."""
    lines = text.splitlines()
    out: list[str] = []
    in_education = False
    removed = 0
    for line in lines:
        stripped = line.strip()
        if EDUCATION_HEADER_RE.match(stripped):
            in_education = True
            removed += 1
            out.append("EDUCATION\n[INSTITUTION_REDACTED] — [SCORE_REDACTED]")
            continue
        if in_education:
            if stripped and (SECTION_HEADER_RE.match(stripped) or (HEADER_STOP_RE.match(stripped) and not DEGREE_REGEX.search(stripped) and len(stripped.split()) <= 4)):
                in_education = False
                out.append(line)
            else:
                if stripped:
                    removed += 1
                continue
        else:
            out.append(line)
    return "\n".join(out), removed


def _extract_skills(text: str) -> tuple[list[str], dict[RoleTrack, int]]:
    found: list[str] = []
    seen_lower: set[str] = set()
    track_counts: dict[RoleTrack, int] = {
        "BACKEND": 0,
        "FRONTEND": 0,
        "DATA": 0,
        "QA": 0,
        "DEVOPS": 0,
    }
    for raw_skill, canonical, track in ALL_SKILLS_SORTED:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(raw_skill)}(?![A-Za-z0-9])", re.IGNORECASE)
        if pat.search(text):
            key = canonical.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                found.append(canonical)
            track_counts[track] += 1  # type: ignore[index]
    return found, track_counts


def _extract_projects(scrubbed_text: str) -> list[BlindProjectClaim]:
    lines = [ln.strip() for ln in scrubbed_text.splitlines()]
    projects: list[BlindProjectClaim] = []
    in_project_section = False
    current_label: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_label, current_lines
        if not current_lines:
            current_label = None
            return
        body = " ".join(current_lines).strip()
        if len(body) < 20:
            current_label = None
            current_lines = []
            return
        skills, _ = _extract_skills(f"{current_label or ''} {body}")
        complexity = [kw for kw in COMPLEXITY_KEYWORDS if kw in body.lower()]
        label = (current_label or f"Project {len(projects) + 1}").strip(" -:•*")
        # Cap summary length to keep prompt context crisp
        projects.append(
            BlindProjectClaim(
                project_label=label[:90],
                architecture_summary=body[:500],
                claimed_technologies=skills[:12],
                complexity_signals=complexity[:8],
            )
        )
        current_label = None
        current_lines = []

    for line in lines:
        if not line:
            continue
        if PROJECT_HEADER_RE.match(line):
            flush()
            in_project_section = True
            continue
        if in_project_section and SECTION_HEADER_RE.match(line) and not PROJECT_HEADER_RE.match(line):
            flush()
            in_project_section = False
            continue
        if in_project_section:
            is_bullet = line.startswith(("-", "•", "*", "–"))
            looks_like_title = (
                not is_bullet
                and len(line) <= 95
                and (line.endswith(":") or "|" in line or not line.endswith("."))
            )
            if looks_like_title:
                flush()
                current_label = line
            else:
                current_lines.append(line.lstrip("-•*– ").strip())
    flush()

    if not projects:
        # Fallback: construct a single unified claim summary from non-redacted lines
        clean_lines = [
            ln for ln in lines
            if ln and not SECTION_HEADER_RE.match(ln) and "[INSTITUTION_REDACTED]" not in ln
            and "[CANDIDATE_REDACTED]" not in ln and "[CONTACT_REDACTED]" not in ln
        ]
        summary = " ".join(clean_lines)[:500]
        if summary:
            skills, _ = _extract_skills(summary)
            complexity = [kw for kw in COMPLEXITY_KEYWORDS if kw in summary.lower()]
            projects.append(
                BlindProjectClaim(
                    project_label="Primary Technical Work",
                    architecture_summary=summary,
                    claimed_technologies=skills[:12],
                    complexity_signals=complexity[:8],
                )
            )
    return projects[:5]


def _infer_experience_band(text: str) -> str:
    m = re.search(r"(?i)\b(\d+)\+?\s*years?\s+(?:of\s+)?experience\b", text)
    if m:
        yrs = int(m.group(1))
        if yrs >= 2:
            return "1_3_YEARS"
        if yrs == 1:
            return "0_1_YEARS"
    if re.search(r"(?i)\bintern(?:ship)?\b", text):
        return "0_1_YEARS"
    return "FRESHER"


def _sub_and_count(pattern: re.Pattern[str], repl: str, text: str) -> tuple[str, int]:
    return pattern.subn(repl, text)


def assert_zero_leak(text: str, forbidden_tokens: list[str]) -> str:
    """
    Zero-Leak Quarantine Validator.
    Scans post-scrub text for any residual PII/institution tokens, hard-masks stray hits,
    and asserts final cleanliness. Raises QuarantineLeakError if any leak persists.
    """
    cleaned = text
    for token in forbidden_tokens:
        if not token or len(token.strip()) < 3:
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(token.strip())}(?![A-Za-z0-9])", re.IGNORECASE)
        cleaned = pat.sub("[REDACTED]", cleaned)

    # Verify zero email/phone/institution leakage remains
    if EMAIL_RE.search(cleaned):
        raise QuarantineLeakError("Quarantine gate blocked text: residual email address detected.")
    for rx in INSTITUTION_REGEXES:
        match = rx.search(cleaned)
        if match and "[INSTITUTION_REDACTED]" not in match.group(0):
            # Hard-mask one more pass, then assert
            cleaned = rx.sub("[INSTITUTION_REDACTED]", cleaned)
            if rx.search(cleaned):
                raise QuarantineLeakError(f"Quarantine gate blocked text: residual institution token '{match.group(0)}'.")
    return cleaned


def scrub_resume(
    raw_text: str,
    *,
    preferred_track: RoleTrack | None = None,
    candidate_name_hint: str | None = None,
    candidate_email_hint: str | None = None,
) -> ScrubResult:
    """Run full deterministic blind PII & college scrubber and produce canonical blind claims + embedding text."""
    redacted_count = 0
    forbidden_tokens: list[str] = []

    # Gather explicit and header-detected identity tokens before stripping
    detected_name_tokens = _detect_header_name_tokens(raw_text)
    forbidden_tokens.extend(detected_name_tokens)
    if candidate_name_hint:
        forbidden_tokens.append(candidate_name_hint.strip())
        for part in candidate_name_hint.strip().split():
            if len(part) >= 3:
                forbidden_tokens.append(part)
    if candidate_email_hint:
        forbidden_tokens.append(candidate_email_hint.strip())
        local_part = candidate_email_hint.split("@")[0]
        if len(local_part) >= 4:
            forbidden_tokens.append(local_part)

    # Also drop exact email local-parts discovered in raw text
    for email in EMAIL_RE.findall(raw_text):
        forbidden_tokens.append(email)
        local_part = email.split("@")[0]
        if len(local_part) >= 4:
            forbidden_tokens.append(local_part)

    # Pass 0: Strip entire EDUCATION block so pedigree cues cannot survive
    text, edu_removed = _strip_education_section(raw_text)
    redacted_count += edu_removed

    # Pass 1: Contact, handles, PINs, GPAs, competitive ranks
    for rx, placeholder in (
        (URL_RE, "[CONTACT_REDACTED]"),
        (EMAIL_RE, "[CONTACT_REDACTED]"),
        (PHONE_RE, "[CONTACT_REDACTED]"),
        (GRADE_RE, "[SCORE_REDACTED]"),
        (RANK_RE, "[SCORE_REDACTED]"),
        (PINCODE_RE, "[LOCATION_REDACTED]"),
    ):
        text, n = _sub_and_count(rx, placeholder, text)
        redacted_count += n

    # Pass 2: Institution gazetteer + generic regional college patterns
    for rx in INSTITUTION_REGEXES:
        text, n = _sub_and_count(rx, "[INSTITUTION_REDACTED]", text)
        redacted_count += n

    # Pass 3: Geographic city/state tokens
    text, n = _sub_and_count(LOCATION_REGEX, "[LOCATION_REDACTED]", text)
    redacted_count += n

    # Pass 4: Candidate name & identity token scrub across entire document
    for tok in sorted(set(forbidden_tokens), key=len, reverse=True):
        if len(tok) < 3:
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", re.IGNORECASE)
        text, n = _sub_and_count(pat, "[CANDIDATE_REDACTED]", text)
        redacted_count += n

    # Pass 5: Remove top blank/redacted-only header lines so embeddings ignore header format differences
    content_lines: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        # Drop pure placeholder lines (e.g., "[CANDIDATE_REDACTED] | [CONTACT_REDACTED]")
        stripped_placeholders = re.sub(r"\[(?:CANDIDATE|CONTACT|LOCATION|INSTITUTION|SCORE|REDACTED)_?REDACTED?\]|[|•·,;\-—\s]", "", s)
        if not stripped_placeholders:
            continue
        content_lines.append(s)

    scrubbed_text = "\n".join(content_lines)
    scrubbed_text = assert_zero_leak(scrubbed_text, forbidden_tokens)

    # Extract canonical technical skills & track
    extracted_skills, track_counts = _extract_skills(scrubbed_text)
    if preferred_track is not None:
        primary_track = preferred_track
    else:
        best_track = max(track_counts.items(), key=lambda item: item[1])[0]
        primary_track = best_track if track_counts[best_track] > 0 else "BACKEND"

    projects = _extract_projects(scrubbed_text)
    exp_band = _infer_experience_band(scrubbed_text)

    # Validate every project field through quarantine gate too
    sanitized_projects: list[BlindProjectClaim] = []
    for proj in projects:
        sanitized_projects.append(
            BlindProjectClaim(
                project_label=assert_zero_leak(proj.project_label, forbidden_tokens),
                architecture_summary=assert_zero_leak(proj.architecture_summary, forbidden_tokens),
                claimed_technologies=proj.claimed_technologies,
                complexity_signals=proj.complexity_signals,
            )
        )

    claims = BlindClaimsPayload(
        experience_band=exp_band,  # type: ignore[arg-type]
        projects=sanitized_projects,
        redacted_entity_count=redacted_count,
    )

    # Build a deterministic canonical embedding string exclusively from scrubbed technical substance
    # Ensures Tier-1 vs. Tier-3 identical resumes produce identical embeddings (cosine sim = 1.0000)
    canonical_parts = [
        f"track:{primary_track}",
        f"experience:{exp_band}",
        "skills:" + ", ".join(sorted(s.lower() for s in extracted_skills)),
    ]
    for p in sanitized_projects:
        canonical_parts.append(
            f"project:{p.project_label} | tech:{', '.join(sorted(t.lower() for t in p.claimed_technologies))} | {p.architecture_summary}"
        )
    embedding_text = assert_zero_leak("\n".join(canonical_parts), forbidden_tokens)

    return ScrubResult(
        scrubbed_text=scrubbed_text,
        extracted_skills=extracted_skills,
        primary_track=primary_track,
        claims=claims,
        redacted_entity_count=redacted_count,
        embedding_text=embedding_text,
        forbidden_tokens_checked=list(set(forbidden_tokens)),
    )
