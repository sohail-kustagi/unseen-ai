"""Comprehensive Indian & global institution, location, and skill taxonomy gazetteers."""

from __future__ import annotations

import re

# Explicit Tier-1 / Tier-2 / Tier-3 names and acronyms commonly seen on Indian & global resumes
INSTITUTION_EXACT_TERMS: tuple[str, ...] = (
    # IITs
    "IIT Bombay", "IIT Delhi", "IIT Madras", "IIT Kanpur", "IIT Kharagpur",
    "IIT Roorkee", "IIT Guwahati", "IIT Hyderabad", "IIT BHU", "IIT Indore",
    "IIT Ropar", "IIT Mandi", "IIT Jodhpur", "IIT Gandhinagar", "IIT Patna",
    "IIT Bhubaneswar", "IIT Tirupati", "IIT Palakkad", "IIT Dharwad", "IIT Bhilai",
    "IIT Jammu", "IIT Goa", "IIT ISM Dhanbad", "IIT Dhanbad",
    "IITB", "IITD", "IITM", "IITK", "IITKGP", "IITR", "IITG", "IITH",
    # NITs
    "NIT Trichy", "NIT Tiruchirappalli", "NIT Surathkal", "NIT Karnataka",
    "NIT Warangal", "NIT Calicut", "NIT Rourkela", "NIT Allahabad", "MNNIT",
    "MNIT Jaipur", "VNIT Nagpur", "NIT Kurukshetra", "NIT Durgapur", "NIT Silchar",
    "NIT Hamirpur", "NIT Jalandhar", "NIT Jamshedpur", "NIT Raipur", "NIT Bhopal",
    "MANIT", "SVNIT Surat", "NIT Patna", "NIT Srinagar", "NIT Meghalaya", "NIT Goa",
    "NITT", "NITK", "NITW", "NITC", "NITR",
    # IIITs & Premier
    "IIIT Hyderabad", "IIITH", "IIIT Bangalore", "IIITB", "IIIT Delhi", "IIITD",
    "IIIT Allahabad", "IIITA", "IIIT Gwalior", "IIIT Jabalpur", "IIIT Lucknow",
    "IIIT Pune", "IIIT Sri City", "IIIT Kota", "IIIT Kottayam",
    "BITS Pilani", "BITS Goa", "BITS Hyderabad", "BITS",
    "IISc Bangalore", "IISc", "IISER", "ISI Kolkata", "ISI Delhi",
    "DTU", "NSUT", "NSIT", "IGDTUW", "Jadavpur University", "Anna University",
    "COEP", "VJTI", "ICT Mumbai", "SPIT Mumbai", "PICT Pune", "MIT Manipal",
    "RVCE", "BMSCE", "MSRIT", "PES University", "PESU", "VIT Vellore", "VIT Chennai",
    "SRM University", "SRMIST", "Thapar", "Manipal", "Amity", "LPU",
    "Lovely Professional University", "Chandigarh University", "KIIT", "SOA University",
    "SNU", "Ashoka University", "Plaksha", "DA-IICT", "DAIICT", "Nirma University",
    "PSG Tech", "SSN College", "CEG Guindy", "MIT Anna", "BIT Mesra", "ISM Dhanbad",
    "Shree Ganesh Regional College of Engineering", "Shree Ganesh College",
    # Global Tier-1
    "MIT", "Massachusetts Institute of Technology", "Stanford", "CMU",
    "Carnegie Mellon", "UC Berkeley", "Harvard", "Caltech", "Oxford", "Cambridge",
    "ETH Zurich", "NUS", "NTU Singapore", "University of Waterloo", "Georgia Tech",
)

# Careful word-boundary regexes (avoid stripping bare "BITS" inside unrelated lower-case words)
INSTITUTION_REGEXES: tuple[re.Pattern[str], ...] = (
    # Explicit exact terms (case-insensitive for full names, uppercase for short acronyms)
    re.compile(
        r"(?<![A-Za-z0-9])(?:"
        + "|".join(
            re.escape(term)
            for term in sorted(INSTITUTION_EXACT_TERMS, key=len, reverse=True)
            if len(term) > 5 or " " in term
        )
        + r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    # Short acronyms matched strictly uppercase (prevents colliding with English words like "bits" or "mit")
    re.compile(
        r"(?<![A-Za-z0-9])(?:"
        + "|".join(
            re.escape(term)
            for term in sorted(INSTITUTION_EXACT_TERMS, key=len, reverse=True)
            if len(term) <= 5 and " " not in term
        )
        + r")(?![A-Za-z0-9])"
    ),
    # Generic institutional structural phrases (catches unseen Tier-2/3 regional colleges)
    re.compile(
        r"(?i)(?<![A-Za-z0-9])(?:(?:indian|national|international|regional|govt\.?|government|state|shri|sri|shree|dr\.?|st\.?|saint|swami|mahatma|sardar|pandit|baba|veer|netaji|raja|rani|new|modern|royal|global|central)\s+)?"
        r"(?:[A-Z][A-Za-z.&'-]{1,25}\s+){0,4}"
        r"(?:institute\s+of\s+technology|institute\s+of\s+information\s+technology|institute\s+of\s+science|"
        r"college\s+of\s+engineering|engineering\s+college|school\s+of\s+engineering|"
        r"institute\s+of\s+engineering|polytechnic|vidyapeeth|viswavidyalaya|mahavidyalaya|university|college)"
        r"(?:\s*(?:,|/|-)\s*[A-Za-z]{2,20})?(?![A-Za-z0-9])"
    ),
    # Bare IIT/NIT/IIIT + optional campus suffix
    re.compile(r"(?<![A-Za-z0-9])(?:IIT|NIT|IIIT)(?:[\s,-]+[A-Z][a-z]+)?(?![A-Za-z0-9])"),
)

# Degree lines removed cleanly during education stripping
DEGREE_REGEX = re.compile(
    r"(?i)\b(?:b\.?\s*tech|m\.?\s*tech|b\.?\s*e\.?|m\.?\s*e\.?|b\.?\s*sc|m\.?\s*sc|bca|mca|bachelor(?:'s)?|master(?:'s)?|ph\.?\s*d|diploma)\b"
)

LOCATION_TERMS: tuple[str, ...] = (
    "Mumbai", "Delhi", "New Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Chennai",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Kanpur", "Nagpur", "Indore",
    "Bhopal", "Patna", "Ranchi", "Bhubaneswar", "Coimbatore", "Kochi", "Trivandrum",
    "Thiruvananthapuram", "Visakhapatnam", "Vizag", "Vadodara", "Surat", "Nashik",
    "Guwahati", "Chandigarh", "Noida", "Gurgaon", "Gurugram", "Ghaziabad", "Faridabad",
    "Mysuru", "Mysore", "Mangaluru", "Mangalore", "Warangal", "Trichy", "Madurai",
    "Vellore", "Manipal", "Pilani", "Roorkee", "Kharagpur", "Dhanbad", "Jabalpur",
    "Gwalior", "Kota", "Udaipur", "Jodhpur", "Amritsar", "Ludhiana", "Dehradun",
    "Raipur", "Bilaspur", "Silchar", "Rourkela", "Agra", "Varanasi", "Prayagraj",
    "Allahabad", "Meerut", "Thane", "Navi Mumbai", "Kalyan",
    "Maharashtra", "Karnataka", "Tamil Nadu", "Telangana", "Andhra Pradesh",
    "Uttar Pradesh", "Madhya Pradesh", "West Bengal", "Gujarat", "Rajasthan",
    "Bihar", "Odisha", "Kerala", "Punjab", "Haryana", "Jharkhand", "Assam",
    "Uttarakhand", "Chhattisgarh", "Himachal Pradesh", "Goa", "India",
    "San Francisco", "New York", "Seattle", "Austin", "Boston", "London", "Singapore",
)

LOCATION_REGEX = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    + "|".join(re.escape(loc) for loc in sorted(LOCATION_TERMS, key=len, reverse=True))
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Canonical technical skill taxonomy mapped to RoleTrack
SKILL_TAXONOMY: dict[str, tuple[str, ...]] = {
    "BACKEND": (
        "Python", "Go", "Golang", "Java", "Spring Boot", "C++", "C#", ".NET",
        "Rust", "Node.js", "Express", "FastAPI", "Django", "Flask", "REST",
        "gRPC", "GraphQL", "PostgreSQL", "Postgres", "MySQL", "MongoDB", "Redis",
        "Kafka", "RabbitMQ", "Celery", "SQL", "SQLAlchemy", "Asyncio",
        "Microservices", "Concurrency", "Indexing", "WebSockets", "Nginx",
    ),
    "FRONTEND": (
        "TypeScript", "JavaScript", "React", "Next.js", "Vue", "Angular",
        "TailwindCSS", "Tailwind", "HTML", "CSS", "Redux", "Zustand", "Vite",
        "Webpack", "Accessibility", "WebRTC", "GraphQL", "Storybook", "Remix",
    ),
    "DATA": (
        "PyTorch", "TensorFlow", "Scikit-Learn", "Pandas", "NumPy", "Spark",
        "PySpark", "Airflow", "dbt", "Snowflake", "BigQuery", "Redshift",
        "ETL", "Kafka", "SQL", "PostgreSQL", "pgvector", "XGBoost", "MLflow",
        "Hugging Face", "Transformers", "LoRA", "RAG", "LangChain", "Statistics",
    ),
    "QA": (
        "Playwright", "Cypress", "Selenium", "Pytest", "Jest", "Vitest",
        "Postman", "JMeter", "K6", "Appium", "TestNG", "JUnit", "CI/CD",
        "Contract Testing", "Regression Testing", "Load Testing", "Automation",
    ),
    "DEVOPS": (
        "Docker", "Kubernetes", "Terraform", "Ansible", "AWS", "GCP", "Azure",
        "Linux", "GitHub Actions", "Jenkins", "Prometheus", "Grafana", "Helm",
        "ArgoCD", "Nginx", "Envoy", "Caddy", "Cloudflare", "Bash",
    ),
}

# Normalize aliases to canonical display names
SKILL_CANONICAL_MAP: dict[str, str] = {
    "golang": "Go",
    "postgres": "PostgreSQL",
    "tailwind": "TailwindCSS",
    "rest": "REST APIs",
    "sklearn": "Scikit-Learn",
    "scikit-learn": "Scikit-Learn",
}

ALL_SKILLS_SORTED: tuple[tuple[str, str, str], ...] = tuple(
    sorted(
        [
            (skill, SKILL_CANONICAL_MAP.get(skill.lower(), skill), track)
            for track, skills in SKILL_TAXONOMY.items()
            for skill in skills
        ],
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

COMPLEXITY_KEYWORDS: tuple[str, ...] = (
    "latency", "throughput", "p99", "p95", "concurrency", "deadlock", "lock",
    "transaction", "acid", "index", "sharding", "partition", "cache", "ttl",
    "rate limit", "idempot", "retry", "backoff", "queue", "stream", "batch",
    "memory", "cpu", "profiling", "benchmark", "oauth", "jwt", "encryption",
    "rollback", "migration", "replication", "failover", "circuit breaker",
)
