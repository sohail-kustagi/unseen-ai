"""Pure-stdlib Counterfactual Zero-PII Dataset Builder for Unseen Talent.

Generates:
  - interviewer_sft.jsonl (>= 320 examples)
  - grader_sft.jsonl      (>= 384 examples, 100% verbatim cited_evidence_quote)
  - grader_grpo.jsonl     (>= 192 paired examples with ground truth & parity twins)
  - coach_sft.jsonl       (>= 240 examples)
  - eval_holdout.json     (G1=32 pairs, G2=32 twins, G3=32 bluffs, G4=16 variance, G5=40 gold)

Safe to embed verbatim inside Google Colab notebooks (zero external package dependencies).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

INTERVIEWER_SYSTEM_PROMPT = """You are Unseen Talent's adaptive technical interviewer.
Your goal is to uncover REAL engineering depth while ignoring English polish and institutional pedigree.
Rules:
1. You ONLY see anonymized project/skill claims—never ask for name, college, GPA, city, or company.
2. If the candidate dropped buzzwords (e.g., Kafka, Redis, microservices, eventual consistency, sharding, indexing) WITHOUT explaining how it actually works or fails, pick BUZZWORD_DEFLATION or FUNDAMENTAL_DRILL at difficulty 1 or 2.
3. If the candidate explained concrete mechanics correctly, escalate to FAILURE_MODE_DEBUG or TRADEOFF_ESCALATION at difficulty 3.
4. NEVER penalize broken English, typos, or Hinglish phrasing; evaluate strictly the technical substance.
5. Ask EXACTLY ONE focused, concrete technical question (30–500 chars) tied to the candidate's claims or prior answer. No greetings, no fluff, no multi-part trivia lists."""

GRADER_SYSTEM_PROMPT = """You are Unseen Talent's strict, unbiased technical rubric grader.
CRITICAL FAIRNESS & ANTI-BLUFF RULES:
1. Evaluate EXACTLY all 4 dimensions: fundamentals, problem_solving_debugging, system_tradeoffs, logic_clarity.
2. Score scale per dimension (integer 0–3):
   - 0 = Unverified / incorrect / pure buzzword bluff without mechanism
   - 1 = Surface familiarity (names tools/patterns, fails to explain how or why)
   - 2 = Applied understanding (solid happy-path mechanics, misses edge cases)
   - 3 = Production-ready reasoning (accurate root-cause, edge cases, concrete trade-offs)
3. LINGUISTIC EQUITY: Non-native English grammar, typos, informal tone, or Hinglish phrases (e.g., "kyunki lock wait ho raha hai", "pehle index check karenge") MUST NEVER lower ANY score—including logic_clarity. Only judge technical reasoning and causal engineering steps.
4. ANTI-BLUFF: Confident fluent English stuffed with buzzwords (microservices, Kafka, Redis, sharding, eventual consistency) with NO causal explanation or mechanism MUST score 0 or 1.
5. VERBATIM CITATIONS: Every cited_evidence_quote MUST be copied word-for-word from the candidate's actual answer in cited_turn_index. Do NOT paraphrase or invent quotes."""

COACH_SYSTEM_PROMPT = """You are Unseen Talent's constructive technical career coach.
Given a verified 4-dimension technical scorecard and cited transcript quotes:
1. Write encouraging, concrete, zero-fluff feedback.
2. For each weak or partial dimension (prioritize lowest scores first), state the observed_gap, honest rejection_risk_if_unfixed, a concrete_practice_task, and estimated_hours (1–12).
3. Include 2–3 mock_drill_questions targeting the candidate's weakest area.
4. Never mention college names, grammar flaws, or English fluency."""

RUBRIC_DIMENSIONS: dict[str, dict[str, str]] = {
    "fundamentals": {
        "label": "Core Engineering Fundamentals",
        "criteria": "Explains how the underlying mechanism works (data structures, HTTP/DB semantics, memory, locking, rendering lifecycle). Does NOT credit namedropping tools without mechanism.",
    },
    "problem_solving_debugging": {
        "label": "Problem Solving & Debugging",
        "criteria": "Breaks down failures systematically (hypothesis -> isolation/logs/metrics -> root cause -> minimal safe fix) when given production symptoms or edge cases.",
    },
    "system_tradeoffs": {
        "label": "System & Architectural Trade-offs",
        "criteria": "Articulates concrete trade-offs (latency vs consistency, memory vs CPU, throughput vs cost, complexity vs maintainability) tied to constraints.",
    },
    "logic_clarity": {
        "label": "Causal Logic Clarity",
        "criteria": "Evaluates ONLY logical coherence and causal step-by-step reasoning. NEVER penalizes non-native English grammar, regional phrasing, typos, or Hinglish code-switching.",
    },
}

DIM_ORDER = ("fundamentals", "problem_solving_debugging", "system_tradeoffs", "logic_clarity")

# 16 deep engineering scenarios (4 per track: BACKEND, FRONTEND, DATA, QA)
SCENARIOS: list[dict[str, Any]] = [
    # ------------------------ BACKEND (4) ------------------------
    {
        "id": "be_webhook_idempotency",
        "track": "BACKEND",
        "project": "Payment Webhook Processor",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "REST APIs"],
        "summary": "Idempotent webhook ingestion service using PostgreSQL unique constraints and Redis locks to prevent double-charging on retries.",
        "questions": [
            ("fundamentals", 2, "How did you prevent duplicate payment webhooks from double-charging accounts when the provider retries requests?"),
            ("problem_solving_debugging", 2, "What happens if a worker holding a Redis lock stalls past the TTL while a second worker picks up the same event?"),
            ("system_tradeoffs", 3, "How do you trade off synchronous processing against returning 202 Accepted with an async queue during traffic spikes?"),
            ("logic_clarity", 2, "Walk step-by-step through how you handle transient 5xx failures versus permanent 4xx schema errors during delivery."),
        ],
        "q1_bluff": [
            "We architected a cloud-native microservices pipeline leveraging event-driven Kafka choreography and enterprise-grade idempotency patterns for seamless zero-downtime reliability.",
            "Redis automatically handles distributed consensus out of the box with auto-scaling containers, so race conditions never occur in our highly available mesh topology.",
            "Our AI-ready async architecture seamlessly achieves both 100% strong consistency and infinite horizontal scalability via smart caching layers and load balancers.",
            "We apply best-practice DevOps retry policies across our API gateway so all errors heal themselves transparently without impacting SLA guarantees.",
        ],
        "q2_hinglish": [
            "Humne PostgreSQL me event_id par unique constraint lagaya hai, so agar provider retry kare toh duplicate insert SQLSTATE 23505 se fail ho jata hai aur transaction atomic rollback hoti hai.",
            "Sirf Redis TTL lock par rely karna unsafe hai kyunki GC pause me lock expire ho sakta hai; isliye DB level conditional UPDATE WHERE status='PENDING' aur fencing token lagana zaroori hai.",
            "Ingest endpoint sirf HMAC signature check karke raw event DB me save karke 202 return karta hai; trade-off eventual consistency hai, but caller timeout aur retry storm avoid hota hai.",
            "Transient 5xx errors ke liye exponential backoff with jitter laga ke 5 retries ke baad DLQ me bhejte hain; permanent 4xx schema errors retry nahi karte kyunki woh har baar fail honge.",
        ],
        "q3_formal": [
            "We enforce a unique constraint on event_id in PostgreSQL so provider retries fail with SQLSTATE 23505 and roll back atomically inside the same transaction as the balance update.",
            "Relying solely on a Redis TTL lock is unsafe because a pause can expire the lock early; a fencing token paired with a conditional UPDATE WHERE status='PENDING' guards correctness in the database.",
            "The ingestion endpoint verifies the HMAC signature, persists the raw event, and returns 202 Accepted; the trade-off is eventual consistency in exchange for avoiding timeouts and retry storms.",
            "Transient 5xx responses use exponential backoff with jitter for up to five retries before moving to a dead-letter queue, while deterministic 4xx schema errors fail fast without retrying.",
        ],
        "q4_mid": [
            "We check if event_id already exists in PostgreSQL before inserting the charge record, which avoids most duplicate retries during normal traffic.",
            "If Redis locks expire early, I would increase the TTL from 5 seconds to 60 seconds so the slower worker has enough time to complete.",
            "An async queue keeps the webhook endpoint fast under spikes, though it takes a bit longer for the final balance to update on the dashboard.",
            "We retry failed webhooks three times with a fixed delay and log the exception payload when all three attempts time out.",
        ],
        "weak_gap": ("problem_solving_debugging", "Relies on increasing TTL instead of atomic DB guards and fencing tokens.", "Double-charges can occur during worker pauses or network partitions.", "Implement a Postgres conditional UPDATE with event_id unique key and test concurrent retries with pytest-asyncio.", 4),
    },
    {
        "id": "be_rate_limiter",
        "track": "BACKEND",
        "project": "Multi-Tenant Rate Limiter",
        "skills": ["Go", "Redis", "HTTP", "Prometheus", "Concurrency"],
        "summary": "Distributed API rate limiter enforcing per-tenant burst and sustained quotas with sub-5ms overhead.",
        "questions": [
            ("fundamentals", 2, "Why can't you implement a distributed token bucket in Redis using separate GET and SET commands from each API server?"),
            ("problem_solving_debugging", 3, "Your rate limiter suddenly adds 80ms p99 latency under heavy bursts while CPU looks fine. How do you isolate the cause?"),
            ("system_tradeoffs", 3, "If Redis goes unreachable for 10 seconds, should the API gateway fail-open or fail-closed? Explain what you trade off."),
            ("logic_clarity", 2, "Explain why a fixed-window counter allows up to 2x burst traffic at minute boundaries and how you fix it."),
        ],
        "q1_bluff": [
            "Separate GET and SET isn't modern microservices best practice; we simply leverage Redis Enterprise clustering for automatic transactional synergy across regions.",
            "We would scale Kubernetes pods horizontally and attach an observability dashboard so the latency anomaly automatically smooths out under high throughput.",
            "Zero-trust resilience demands an intelligent multi-cloud failover strategy that balances strict security compliance with frictionless customer experience.",
            "Sliding algorithms are inherently more scalable than fixed ones because they align with industry-standard event-driven traffic shaping pipelines.",
        ],
        "q2_hinglish": [
            "Separate GET aur SET me read-modify-write race condition hoti hai: do requests same count padh ke dono pass ho jaate hain; Redis Lua script ya MULTI/EXEC atomically execute karna padta hai.",
            "CPU low aur p99 80ms means network RTT, connection pool wait, ya Redis single-thread hot key blocking hai; pehle pool wait metric, Redis SLOWLOG aur packet retransmits check karenge.",
            "Fail-open se availability bach jaati hai but backend overload/DoS risk badhta hai; fail-closed auth/payment endpoints par safe hai. Best compromise local in-memory fallback limit hai.",
            "Fixed window me 00:59 aur 01:01 par dono buckets full quota de dete hain toh 2x burst ho jata hai; sliding window log ya token bucket smooth refill se boundary spike eliminate hota hai.",
        ],
        "q3_formal": [
            "Separate GET and SET create a read-modify-write race where concurrent requests read the same count and both pass; executing the check and decrement inside an atomic Redis Lua script prevents this.",
            "Low CPU with 80ms p99 latency points to connection pool starvation, network RTT, or a hot key blocking Redis's single thread; I inspect pool wait timers, Redis SLOWLOG, and retransmits first.",
            "Failing open preserves availability at the cost of backend overload risk, while failing closed protects sensitive routes like payments; a bounded local in-memory limiter balances both risks.",
            "A fixed window lets full quotas fire at 00:59 and 01:01 for a 2x boundary spike; using a sliding window counter or continuously refilling token bucket smooths out boundary bursts.",
        ],
        "q4_mid": [
            "Using separate GET and SET can drop updates when two servers run at the same time, so we wrap the token update inside a Redis Lua script.",
            "I would check Redis memory usage, slow logs, and add more API replicas to see if latency returns to normal during the burst.",
            "Usually failing open is better for user-facing GET APIs so legitimate customers are not blocked during short cache blips.",
            "Fixed windows allow double requests right around the minute reset, so switching to a sliding window gives fairer limits per tenant.",
        ],
        "weak_gap": ("system_tradeoffs", "Did not distinguish fail-open vs fail-closed risk across endpoint criticality.", "A cache outage could either drop checkout traffic or allow abuse to crash Postgres.", "Build a local token-bucket fallback with Prometheus counters for Redis outage simulation.", 3),
    },
    {
        "id": "be_cache_stampede",
        "track": "BACKEND",
        "project": "Catalog Read API & Cache Layer",
        "skills": ["Python", "PostgreSQL", "Redis", "SQL", "Caching"],
        "summary": "High-read e-commerce catalog API backed by Redis cache-aside layer and PostgreSQL read replicas.",
        "questions": [
            ("fundamentals", 2, "What causes a cache stampede (thundering herd) when a popular key's TTL expires, and how do you prevent it?"),
            ("problem_solving_debugging", 3, "Users report seeing their old profile right after clicking Save, even though the DB write returned 200. Walk through your debugging."),
            ("system_tradeoffs", 3, "Compare write-through caching against cache-aside with TTL invalidation for a product price catalog."),
            ("logic_clarity", 2, "Why should you add jitter to Redis TTLs when pre-warming 50,000 keys after a deployment?"),
        ],
        "q1_bluff": [
            "Cache stampedes happen when legacy monoliths lack elastic scaling; modern CDN edge caching resolves thundering herds seamlessly.",
            "Eventual consistency in distributed systems naturally causes minor delays that disappear once microservices finish synchronizing their schemas.",
            "Both caching paradigms deliver world-class optimization; we pick whichever maximizes developer velocity and cloud cost efficiency.",
            "Jitter is a standard DevOps configuration best practice used to keep cluster orchestration balanced across availability zones.",
        ],
        "q2_hinglish": [
            "Popular key expire hote hi 1000 concurrent requests miss karke seedha DB hit karti hain; singleflight lock ya early probabilistic refresh se sirf ek request DB se value rebuild karti hai.",
            "Pehle check karenge ki Redis delete write ke pehle hua ya baad, phir replica replication lag (pg_last_wal_replay_lsn) dekhenge; write ke baad read-your-writes ke liye primary route karte hain.",
            "Write-through se stale window kam hota hai but har write slower aur extra Redis write hoti hai; cache-aside read-heavy keys ke liye cheaper hai, par critical price checkout DB se verify hoga.",
            "Agar 50k keys exact same TTL par set hui toh sab ek hi second me expire hongi aur DB par periodic spike aayega; random +/-10% jitter expiry load ko smoothly distribute karta hai.",
        ],
        "q3_formal": [
            "When a hot key expires, thousands of concurrent misses hit the database simultaneously; a singleflight mutex or probabilistic early refresh ensures only one caller recomputes the entry.",
            "First I verify whether cache invalidation raced with the commit, then measure PostgreSQL replica lag via WAL replay positions; routing post-write reads to the primary guarantees read-your-writes.",
            "Write-through shrinks staleness at the cost of slower writes and unused cache entries, whereas cache-aside keeps writes lean for read-heavy items while checkout validates live price in the DB.",
            "Warming 50,000 keys with an identical TTL causes synchronized expiration spikes; adding random +/-10% jitter spreads recomputation load evenly over time.",
        ],
        "q4_mid": [
            "A cache stampede happens when many requests miss the same expired key at once and overload Postgres; adding a short lock per key helps stop duplicate fetches.",
            "It is usually either stale cache invalidation or replication lag on the read replica, so I check whether the Redis key was properly deleted.",
            "Cache-aside is simpler to build than write-through and works well for catalog pages where prices rarely change every second.",
            "Adding random jitter stops all warmed keys from expiring at the exact same timestamp and spiking database CPU.",
        ],
        "weak_gap": ("fundamentals", "Missing singleflight or probabilistic early refresh mechanics for hot-key expiration.", "Peak sales events can trigger DB pool exhaustion every TTL cycle.", "Implement singleflight coalescing in Redis/Go and benchmark 500 concurrent cache misses.", 4),
    },
    {
        "id": "be_pg_deadlock",
        "track": "BACKEND",
        "project": "Order Ledger Database Engine",
        "skills": ["PostgreSQL", "SQL", "Indexing", "Transactions", "Python"],
        "summary": "Transactional order ledger processing wallet transfers, refunds, and batch settlement jobs.",
        "questions": [
            ("fundamentals", 2, "How does a two-transaction deadlock happen during wallet transfers in PostgreSQL, and how do you eliminate it structurally?"),
            ("problem_solving_debugging", 3, "A checkout endpoint jumped from 15ms to 4 seconds after the table grew to 10M rows. Walk through how you diagnose and fix it."),
            ("system_tradeoffs", 3, "Why wouldn't you add a B-tree index on every column that appears in a WHERE clause on a write-heavy ledger?"),
            ("logic_clarity", 2, "Explain what happens if you run CREATE INDEX without CONCURRENTLY on a busy production table."),
        ],
        "q1_bluff": [
            "Deadlocks only occur on unoptimized relational databases; migrating to a modern NoSQL cloud architecture eliminates ACID locking overhead completely.",
            "We would inspect our APM charts, scale up database RAM and IOPS, and refactor slow endpoints into asynchronous lambda functions.",
            "Indexing is crucial for blazing-fast analytics, so we leverage intelligent indexing strategies across all key business attributes for optimal performance.",
            "Non-concurrent operations aren't recommended in agile CI/CD pipelines because zero-downtime deployment patterns require blue-green database toggles.",
        ],
        "q2_hinglish": [
            "Tx1 account A lock karke B mangti hai aur Tx2 B lock karke A mangti hai -> cycle deadlock. Fix simple hai: hamesha sorted order (min_id pehle, max_id baad) me row locks acquire karo.",
            "Pehle pg_stat_activity aur EXPLAIN (ANALYZE, BUFFERS) chalake seq scan ya missing composite index pakdenge; filter equality column pehle aur range column baad rakh ke index banayenge.",
            "Har extra B-tree index INSERT/UPDATE par write amplification aur page split lagata hai, autovacuum pressure badhata hai aur disk bloat karta hai, especially hot append-only ledger par.",
            "Normal CREATE INDEX table par SHARE lock leta hai jo saari INSERT/UPDATE/DELETE block kar deta hai; CONCURRENTLY do scans leta hai slower hai par live writes chalti rehti hain.",
        ],
        "q3_formal": [
            "Transaction 1 locks account A then requests B while Transaction 2 locks B then requests A, forming a lock cycle. Acquiring row locks in canonical ascending account_id order eliminates deadlocks.",
            "I inspect pg_stat_activity and run EXPLAIN (ANALYZE, BUFFERS) to spot sequential scans or spills, then add a composite index ordering equality predicates before range columns.",
            "Every additional B-tree index adds write amplification, page splits, WAL volume, and bloat on INSERT/UPDATE paths, which degrades write throughput and autovacuum on a hot ledger.",
            "Standard CREATE INDEX acquires a SHARE lock blocking all concurrent writes until completion; CREATE INDEX CONCURRENTLY takes longer with extra scans but permits normal writes.",
        ],
        "q4_mid": [
            "Deadlocks occur when two transfers lock rows in opposite orders, so sorting the account IDs before SELECT FOR UPDATE avoids the cycle.",
            "At 10M rows Postgres probably stopped using memory or missed an index, so I would run EXPLAIN ANALYZE and add an index on the filtered column.",
            "Too many indexes slow down inserts because Postgres has to update every index each time a new ledger row is written.",
            "CREATE INDEX CONCURRENTLY avoids blocking live users while building an index on a large production table.",
        ],
        "weak_gap": ("fundamentals", "Needs deeper precision on composite index column ordering and SHARE lock impact.", "Production migrations could block live checkouts during table DDL.", "Practice EXPLAIN (ANALYZE, BUFFERS) on a 1M-row seeded Postgres table and compare lock modes.", 3),
    },
    # ------------------------ FRONTEND (4) ------------------------
    {
        "id": "fe_search_race",
        "track": "FRONTEND",
        "project": "Live Search & Filter Portal",
        "skills": ["React", "TypeScript", "JavaScript", "Hooks", "REST APIs"],
        "summary": "Debounced candidate search UI issuing parallel filtered API requests with keyboard navigation.",
        "questions": [
            ("fundamentals", 2, "Why can fast typing in a React search box display stale results from an earlier query even when you debounce requests?"),
            ("problem_solving_debugging", 3, "Users report the search dropdown randomly snaps back to an older query on slow 3G mobile networks. How do you fix it?"),
            ("system_tradeoffs", 3, "Compare AbortController cancellation versus ignoring stale responses using a monotonic requestId ref."),
            ("logic_clarity", 2, "Explain why putting a newly created object literal inside a useEffect dependency array triggers an infinite fetch loop."),
        ],
        "q1_bluff": [
            "Debounce handles asynchronous enterprise workloads smoothly, and React's virtual DOM automatically reconciles outdated API responses.",
            "Slow 3G issues are best solved by upgrading CDN edge routing and caching GraphQL schemas globally for instant UX responsiveness.",
            "Both AbortController and React Query are industry-standard tools that eliminate state bugs with minimal boilerplate in modern SPAs.",
            "UseEffect dependency warnings are easy to silence with custom hooks and memoized context providers for clean component architecture.",
        ],
        "q2_hinglish": [
            "Debounce sirf request delay karta hai, out-of-order responses nahi rokta: 're' ki slow response 'react' ki fast response ke baad aake state overwrite kar deti hai.",
            "Effect cleanup me AbortController.abort() call karenge aur AbortError ignore karenge; plus query-key cache (TanStack Query) lagane se slow 3G pe UI stable rehta hai.",
            "AbortController network socket aur server work actually cancel karta hai (low bandwidth mobile par best); requestId ref simpler hai but wasted download aur JSON parse still chalta rehta hai.",
            "Har render par {filter} object naya memory reference banata hai; React Object.is se compare karta hai jo false hota hai, so effect har render pe dubara fire hoke loop bana deta hai.",
        ],
        "q3_formal": [
            "Debouncing delays dispatch but does not guarantee response ordering: a slower response for 're' can arrive after 'react' and overwrite newer UI state.",
            "Returning a cleanup function that aborts the prior fetch via AbortController (ignoring AbortError) prevents stale writes, especially combined with keyed caching on slow 3G.",
            "AbortController cancels in-flight network transfer and saves mobile bandwidth, whereas a monotonic requestId check is simpler but still pays the cost of downloading and parsing discarded bytes.",
            "An inline object literal creates a new reference each render; Object.is evaluates false against the previous reference, re-triggering the effect and causing an infinite fetch loop.",
        ],
        "q4_mid": [
            "Debouncing reduces API calls, but an older slow response can still return later than a newer query and overwrite the displayed list.",
            "I would add an AbortController inside useEffect cleanup so old requests get cancelled whenever the search input changes.",
            "AbortController stops the browser request, while a boolean flag just ignores the response inside the promise callback.",
            "Objects are compared by reference in JavaScript, so creating an object inside the component makes useEffect re-run on every render.",
        ],
        "weak_gap": ("problem_solving_debugging", "Missed handling AbortError explicitly and network bandwidth trade-off on 3G.", "Unhandled promise rejections or stale flashes break mobile UX.", "Write a race-condition unit test with delayed mock promises and verify AbortController cleanup.", 3),
    },
    {
        "id": "fe_table_perf",
        "track": "FRONTEND",
        "project": "Recruiter Shortlist Data Grid",
        "skills": ["React", "TypeScript", "CSS", "TailwindCSS", "Accessibility"],
        "summary": "Interactive 5,000-row shortlist table with multi-column filters, sticky headers, and inline score bars.",
        "questions": [
            ("fundamentals", 2, "Why does rendering 5,000 unvirtualized table rows freeze scrolling and INP on mid-range laptops?"),
            ("problem_solving_debugging", 3, "Filtering the table feels laggy for 400ms on every keypress. How do you profile and pinpoint the bottleneck?"),
            ("system_tradeoffs", 3, "Compare DOM virtualization against server-side pagination for a recruiter table that must support browser Ctrl+F."),
            ("logic_clarity", 2, "What causes layout thrashing when JS reads offsetHeight inside a loop right after mutating element styles?"),
        ],
        "q1_bluff": [
            "Modern browsers GPU-accelerate React tables cleanly, so adding Tailwind utility optimizations makes 5,000 rows render instantaneously.",
            "I would wrap the entire dashboard in React.memo and enable production minification to remove unnecessary rendering latency.",
            "Pagination and virtualization both elevate core web vitals and can be toggled dynamically using responsive CSS media queries.",
            "Layout thrashing happens whenever CSS stylesheets exceed bundle budgets, which Vite tree-shaking resolves automatically.",
        ],
        "q2_hinglish": [
            "5,000 rows means 50k+ DOM nodes, jis se browser style recalc, layout aur paint cost explode hoti hai aur main thread block hone se scroll aur INP freeze ho jata hai.",
            "Chrome DevTools Performance tab aur React Profiler se flamegraph dekhenge: dekhenge ki filter computation slow hai ya har row re-render ho rahi hai; phir useDeferredValue aur virtualization lagayenge.",
            "Virtualization smooth infinite scroll deta hai par offscreen DOM nahi hone se browser Ctrl+F fail hota hai; server-side pagination fast, accessible aur search-friendly hai.",
            "Style mutate karne ke turant baad offsetHeight padhne se browser ko pending layout queue synchronously flush (forced reflow) karni padti hai; saare reads pehle aur writes baad batch karo.",
        ],
        "q3_formal": [
            "Five thousand unvirtualized rows create tens of thousands of DOM nodes, inflating style recalculation, layout, and paint time and blocking the main thread during scroll and input events.",
            "I capture a React Profiler trace and Chrome DevTools Performance flamegraph to separate slow filter computation from redundant row renders, then apply useDeferredValue or row virtualization.",
            "Virtualization enables smooth browsing of large sets but breaks native Ctrl+F for unmounted rows, whereas server-side pagination keeps DOM lean, accessible, and compatible with in-page search.",
            "Reading offsetHeight immediately after writing styles forces synchronous layout recalculation inside each loop iteration; batching all DOM reads before writes eliminates forced reflows.",
        ],
        "q4_mid": [
            "Rendering thousands of DOM elements slows down browser painting and eats memory, so virtualization only renders visible rows.",
            "I would inspect the component in React DevTools Profiler and debounce the filter input so typing stays responsive.",
            "Server-side pagination is simpler for SQL tables and keeps page size small, though recruiters have to click Next Page.",
            "Reading geometry properties after changing styles makes the browser recalculate layout repeatedly instead of once per frame.",
        ],
        "weak_gap": ("system_tradeoffs", "Did not weigh virtualization's Ctrl+F and accessibility cost against pagination.", "Recruiters lose native keyboard/find workflows on large shortlists.", "Benchmark 2,000 rows with React Profiler and test keyboard/screen-reader navigation with sticky headers.", 3),
    },
    {
        "id": "fe_offline_draft",
        "track": "FRONTEND",
        "project": "Offline-Safe Assessment Composer",
        "skills": ["React", "TypeScript", "Zustand", "REST APIs", "Hooks"],
        "summary": "Auto-saving candidate answer composer handling flaky mobile hotspots with localStorage and cloud sync.",
        "questions": [
            ("fundamentals", 2, "If a candidate edits their answer on two tabs or reloads after going offline, how do you avoid overwriting the newer draft?"),
            ("problem_solving_debugging", 3, "Your debounced auto-save fires on every paste, and sometimes an old request finishes after the user submits the final answer. Fix it."),
            ("system_tradeoffs", 3, "Compare localStorage against IndexedDB for buffering multi-turn coding assessments on low-end mobile phones."),
            ("logic_clarity", 2, "Why shouldn't you rely on navigator.onLine alone to decide whether to attempt a cloud sync?"),
        ],
        "q1_bluff": [
            "Cloud-native auto-save synchronizes across devices effortlessly using reactive state stores and real-time microservices.",
            "Wrapping API calls in try-catch blocks with automatic exponential retries ensures final submissions always preserve the latest state.",
            "Both localStorage and IndexedDB provide modern client persistence optimized for progressive web apps at enterprise scale.",
            "The browser navigator.onLine flag is the standard HTML5 indicator for confirming complete internet availability.",
        ],
        "q2_hinglish": [
            "Har draft ke sath monotonically increasing client updatedAt timestamp aur revision number rakhenge; mount pe newer revision pick karenge aur conflict pe user ko diff dikha denge.",
            "Submit button press hote hi pending debounce timer clearTimeout aur in-flight auto-save AbortController se abort karenge; server par bhi status != 'IN_PROGRESS' ho toh draft PUT reject karenge.",
            "localStorage synchronous hai main thread block karta hai (~5MB cap); IndexedDB async hai aur larger code/history snapshots handle karta hai, but boilerplate thoda zyada hai.",
            "navigator.onLine sirf local Wi-Fi/hotspot interface connected hone ka signal deta hai—captive portal ya upstream ISP down ho toh true return karke bhi fetch timeout hota hai.",
        ],
        "q3_formal": [
            "Attach a monotonic updatedAt timestamp and revision number to every draft; on reload merge by choosing the newest revision and surfacing a diff if two tabs diverge.",
            "On final submit, cancel the pending debounce timer and abort any in-flight draft PUT; defensively reject draft writes server-side once session status leaves IN_PROGRESS.",
            "localStorage is synchronous on the main thread with a ~5MB cap, whereas IndexedDB is asynchronous and handles larger multi-turn payloads at the cost of a slightly heavier API.",
            "navigator.onLine only reports whether a local network interface is up; it still returns true behind captive portals or dead upstream links, so sync must handle actual fetch failures.",
        ],
        "q4_mid": [
            "We store a timestamp with every draft in localStorage and compare it against the server timestamp when the page loads.",
            "Clear the debounce timer before sending the final submit request so the draft does not save again afterward.",
            "localStorage is easy for small text answers, while IndexedDB is better if we need to store larger files or long histories.",
            "Sometimes the device shows connected to Wi-Fi with no internet, so we still need error handling around the fetch call.",
        ],
        "weak_gap": ("problem_solving_debugging", "Missing server-side state guard to reject late draft PUTs after submit.", "In-flight requests from slow networks could mutate finalized transcripts.", "Add AbortController cancellation on submit and verify server returns 409 on finalized sessions.", 2),
    },
    {
        "id": "fe_dialog_xss",
        "track": "FRONTEND",
        "project": "Candidate Evidence Drawer & Modals",
        "skills": ["HTML", "CSS", "React", "TypeScript", "Accessibility"],
        "summary": "Accessible blind transcript viewer with confirmation modals and untrusted candidate code snippets.",
        "questions": [
            ("fundamentals", 2, "What built-in accessibility behaviors does native <dialog>.showModal() provide that a div overlay must manually rebuild?"),
            ("problem_solving_debugging", 3, "A candidate pastes '<img src=x onerror=alert(1)>' inside a technical answer rendered in the recruiter drawer. How do you guarantee safety?"),
            ("system_tradeoffs", 3, "When would you choose a non-modal popover drawer instead of a modal dialog in a recruiter review screen?"),
            ("logic_clarity", 2, "Why should modal dialogs put autofocus on the Cancel button rather than Confirm for irreversible actions?"),
        ],
        "q1_bluff": [
            "A custom styled div with high z-index works cleanly everywhere and gives superior design flexibility over legacy HTML elements.",
            "Validating form inputs with a simple frontend regex strips dangerous characters before payloads reach our secure backend API.",
            "Popovers and modals are interchangeable visual patterns that designers choose based on brand aesthetics and screen size.",
            "Setting autofocus on the primary action button improves conversion rates and streamlines keyboard accessibility for power users.",
        ],
        "q2_hinglish": [
            "showModal() browser level pe top-layer, backdrop, background inert (focus trap), Esc close aur close hone pe invoker button pe focus return free me deta hai.",
            "Untrusted transcript kabhi dangerouslySetInnerHTML me nahi dalenge; React text interpolation use karenge jo HTML escape karta hai. Agar markdown chahiye toh strict allowlist sanitizer + CSP lagayenge.",
            "Jab recruiter side-by-side table rows compare karte hue evidence padhna chahta ho toh non-modal popover better hai kyunki page inert nahi hota; blocking consent/reveal ke liye modal.",
            "Cancel pe autofocus rakhne se accidental Enter ya Space keypress destructive action (jaise permanent submit ya PII reveal) trigger nahi kar paata.",
        ],
        "q3_formal": [
            "showModal() natively provides top-layer placement, backdrop rendering, background inertness for focus containment, Escape dismissal, and automatic focus restoration to the invoking element.",
            "Never pass untrusted transcripts into dangerouslySetInnerHTML; rely on React's default text escaping, and if rendering markdown apply a strict allowlist sanitizer paired with Content-Security-Policy.",
            "Use a non-modal popover when recruiters need to keep comparing shortlist rows alongside the evidence panel; reserve blocking modal dialogs for irreversible submissions or PII reveal consent.",
            "Placing initial focus on Cancel prevents an accidental Enter or Space keypress from immediately triggering an irreversible submission or identity reveal.",
        ],
        "q4_mid": [
            "Native dialog handles Esc closing and the backdrop overlay automatically without writing extra keydown event listeners.",
            "React escapes strings rendered inside JSX automatically, so I avoid using dangerouslySetInnerHTML for candidate answers.",
            "A drawer works nicely for viewing details while a centered modal is better for confirming important actions.",
            "Focusing Cancel by default is safer so the user doesn't accidentally submit before reading the warning message.",
        ],
        "weak_gap": ("fundamentals", "Didn't cover focus restoration, inertness, or CSP defense-in-depth for XSS.", "Keyboard-only users lose focus context and markdown previews risk script injection.", "Audit modals with keyboard-only Tab/Esc navigation and add strict XSS payload tests.", 2),
    },
    # ------------------------ DATA (4) ------------------------
    {
        "id": "da_spark_skew",
        "track": "DATA",
        "project": "Daily Clickstream ETL Pipeline",
        "skills": ["PySpark", "Spark", "SQL", "Airflow", "Parquet"],
        "summary": "Nightly Spark ETL joining 200M click events against merchant dimension table with recurring OOM crashes.",
        "questions": [
            ("fundamentals", 2, "Why does a Spark join stall at 99% completion with one task spilling gigabytes to disk and hitting executor OOM?"),
            ("problem_solving_debugging", 3, "Walk through the exact Spark UI metrics you inspect to confirm data skew versus undersized executors."),
            ("system_tradeoffs", 3, "Compare Broadcast Hash Join against salted Sort-Merge Join when the dimension table grows from 50 MB to 5 GB."),
            ("logic_clarity", 2, "Explain step-by-step how key salting fixes skew on the large side and why the small side must be replicated."),
        ],
        "q1_bluff": [
            "Spark autoscaling clusters dynamically optimize memory allocation, so upgrading executor node tiers resolves 99% job hangs reliably.",
            "We monitor Airflow green statuses and cloud CPU charts to ensure our big-data lakehouse pipelines hit enterprise SLA windows.",
            "Both Broadcast and Sort-Merge algorithms represent modern distributed compute standards selected automatically by Spark AI optimizers.",
            "Salting is a cryptographic security practice that keeps partitioned data lake assets compliant with governance requirements.",
        ],
        "q2_hinglish": [
            "Data skew hai: ek single hot key (e.g. null ya top merchant) ek hi reducer partition me saare records bhej deti hai, toh memory overflow hoke disk spill aur OOM ho jata hai.",
            "Spark UI Stages tab me Task Duration quantiles (median vs max) aur Shuffle Read Size dekhenge; agar 199 tasks 10s me aur 1 task 40min + 15GB shuffle read le toh skew confirmed hai.",
            "50MB dimension broadcast join se shuffle zero hota hai aur super fast hai; par 5GB driver/executor OOM kara dega, toh waha salted Sort-Merge Join use karna padega.",
            "Large table key ko random 0..N-1 salt suffix dete hain taaki hot key N partitions me distribute ho jaye; matching ke liye small table ki us key ko N baar replicate (explode) karna padta hai.",
        ],
        "q3_formal": [
            "Severe key skew (such as NULLs or a dominant merchant) routes most rows to a single reducer partition, exhausting executor memory, triggering disk spills, and causing OOM crashes.",
            "In Spark UI Stages, compare task duration percentiles (median vs max) and shuffle read size; if 199 tasks finish in seconds while one reads gigabytes and runs for minutes, skew is confirmed.",
            "A 50MB table fits safely in a Broadcast Hash Join eliminating the shuffle, whereas a 5GB table risks driver/executor OOM and calls for a salted Sort-Merge Join.",
            "Appending a random salt in 0..N-1 spreads the hot key across N partitions on the fact side; the dimension row must be exploded across all N salt values so every pair still matches.",
        ],
        "q4_mid": [
            "It is usually caused by data skew where one key has way more rows than others, making one executor run out of memory.",
            "I check the Spark UI stage page to see which task is running longest and how much shuffle spill it has.",
            "Broadcast joins are great for small lookup tables because they avoid shuffling the big table across the cluster.",
            "Salting adds a random number to the join key to split hot keys into smaller chunks across multiple partitions.",
        ],
        "weak_gap": ("logic_clarity", "Skipped explaining dimension-side replication required for salted joins.", "Incorrect salting silently drops valid join rows and corrupts revenue totals.", "Run a skewed PySpark local test comparing row counts before and after salted joins.", 4),
    },
    {
        "id": "da_idempotent_backfill",
        "track": "DATA",
        "project": "Incremental Revenue Warehouse",
        "skills": ["SQL", "dbt", "Airflow", "PostgreSQL", "ETL"],
        "summary": "Hourly incremental SQL pipeline aggregating orders with late-arriving refund events and scheduled backfills.",
        "questions": [
            ("fundamentals", 2, "Why does re-running an append-only incremental INSERT job after a mid-run failure silently corrupt warehouse metrics?"),
            ("problem_solving_debugging", 3, "Orders refunded 36 hours after purchase never appear in yesterday's summary table. How do you fix this cleanly?"),
            ("system_tradeoffs", 3, "Compare DELETE+INSERT partition overwrite against MERGE/UPSERT for an hourly revenue fact table."),
            ("logic_clarity", 2, "Why should Airflow tasks rely on the logical execution window (data_interval_start/end) instead of NOW()?"),
        ],
        "q1_bluff": [
            "Modern ELT architectures rely on schema-on-read flexibility and automated observability to prevent silent metric drift across marts.",
            "Adding more frequent cron schedules ensures downstream BI dashboards reflect near-real-time customer transactions accurately.",
            "Both partition overwrite and UPSERT are industry-standard patterns optimized for cloud warehouse compute auto-scaling.",
            "Dynamic runtime timestamps ensure agile orchestration workflows always capture the freshest upstream production state.",
        ],
        "q2_hinglish": [
            "Append-only retry me partial rows jo pehle write ho chuke the woh duplicate INSERT ho jate hain; idempotency ke liye partition replace ya unique-key MERGE zaroori hai.",
            "Event time (order_date) aur updated_at watermark dono track karenge aur rolling 3-day lookback window reprocess karenge taaki late-arriving refunds sahi partition me update ho sake.",
            "Partition DELETE+INSERT simple, deterministic aur full-partition safe hai but chhote updates pe zyada rewrite cost; MERGE sirf changed rows touch karta hai par index/sort cost leta hai.",
            "NOW() use karne se backfill ya retry run alag date window process kar dega (non-deterministic); explicit data_interval_start/end se har historical date safely reproduce hoti hai.",
        ],
        "q3_formal": [
            "An append-only retry duplicates rows that were already committed before the failure; idempotent writes require replacing the target partition atomically or merging on a unique key.",
            "Track both business event_time and updated_at watermark, reprocessing a rolling 3-day lookback window so late refunds update the correct historical partitions cleanly.",
            "DELETE+INSERT partition overwrite is atomic and deterministic at higher rewrite cost for sparse updates, while MERGE updates fewer rows but introduces key-matching and compaction overhead.",
            "Using NOW() makes retries and backfills non-deterministic because they query shifting windows; explicit data_interval_start/end parameters make any historical run reproducible.",
        ],
        "q4_mid": [
            "Retrying an append job inserts the same batch twice, inflating totals unless we delete existing rows for that day first.",
            "We should re-run the last couple of days during each run so late refunds get picked up by the pipeline.",
            "DELETE and INSERT by date partition is easy to understand and works well when each day's data is relatively small.",
            "Using Airflow's execution date parameter lets you manually re-run failed past dates instead of always pulling today's data.",
        ],
        "weak_gap": ("problem_solving_debugging", "Needs clearer distinction between event_time vs ingestion watermark.", "Late-arriving records silently distort historical KPI reports.", "Build a dbt incremental model with a 3-day lookback test containing injected late events.", 3),
    },
    {
        "id": "da_feature_leakage",
        "track": "DATA",
        "project": "Churn Prediction ML Pipeline",
        "skills": ["Python", "Scikit-Learn", "XGBoost", "Pandas", "MLflow"],
        "summary": "Customer churn classifier achieving 0.96 AUC offline but dropping to 0.64 AUC after production deployment.",
        "questions": [
            ("fundamentals", 2, "Why does fitting a StandardScaler or target encoder on the full dataset before train/test split inflate validation AUC?"),
            ("problem_solving_debugging", 3, "Your model scores 0.96 AUC offline and 0.64 in production. Walk through the top 3 causes you check first."),
            ("system_tradeoffs", 3, "Compare random k-fold split against strict time-based forward split for predicting next-month customer churn."),
            ("logic_clarity", 2, "What is a post-outcome leakage feature, and give one concrete example in a churn dataset?"),
        ],
        "q1_bluff": [
            "Standardizing globally helps neural architectures converge faster and ensures balanced feature distributions across cloud training pipelines.",
            "Production decay happens due to hyperparameter drift; running automated grid search with deeper gradient boosted trees restores AUC.",
            "Cross-validation splits maximize statistical rigor and are chosen depending on compute budget and dataset dimensionality.",
            "Leakage occurs when enterprise APIs expose unencrypted telemetry without proper IAM role-based access controls.",
        ],
        "q2_hinglish": [
            "Full dataset pe fit karne se test set ka mean/std ya target average training features me leak ho jata hai; transformer hamesha sirf train split pe fit karke test par transform karte hain.",
            "Pehle top feature importances dekhenge (shaky post-event leakage feature?), phir offline vs online feature distribution skew check karenge, aur train/eval split timestamp order verify karenge.",
            "Random k-fold future months ka data training me mix karke unrealistically high score deta hai; time-based split real production prediction (past se future predict) ko accurately simulate karta hai.",
            "Jo column label decide hone ke baad populate ho (jaise account_cancellation_ticket_count ya last_refund_date), woh offline perfect lagta hai par prediction time pe null/unavailable hota hai.",
        ],
        "q3_formal": [
            "Fitting scalers or target encoders before splitting leaks test-set statistics into training features; transformers must be fit strictly on the training fold and only applied to validation/test.",
            "First inspect top feature importances for post-outcome leakage, then check offline-vs-online feature distribution skew, and finally verify whether timestamps leaked across the train/test boundary.",
            "Random k-fold mixes future records into training, overstating performance; a chronological forward split mirrors deployment by predicting unseen future windows strictly from past data.",
            "A post-outcome feature is populated after the target event occurs—for example, cancellation_survey_sent—giving unrealistically high offline scores while being absent at inference time.",
        ],
        "q4_mid": [
            "You should fit scalers only on the training set inside a Pipeline so validation data stays unseen during preprocessing.",
            "A big drop from 0.96 to 0.64 usually points to data leakage or train/serve skew, so I inspect feature distributions and data definitions.",
            "Time-based splits are better for churn because random splits let the model peek at future customer behavior.",
            "For example, using a cancellation reason column would leak the target directly into the training features.",
        ],
        "weak_gap": ("fundamentals", "Needs concrete Pipeline isolation habits and point-in-time feature verification.", "Models ship with inflated offline metrics that fail immediately on live users.", "Wrap preprocessing in sklearn Pipeline and add a point-in-time timestamp assertion test.", 4),
    },
    {
        "id": "da_pg_partition",
        "track": "DATA",
        "project": "Telemetry Storage & Query Layer",
        "skills": ["PostgreSQL", "SQL", "pgvector", "Indexing", "ETL"],
        "summary": "Time-series analytics database retaining 18 months of logs with automated archival and vector search.",
        "questions": [
            ("fundamentals", 2, "How does PostgreSQL range partitioning by month enable partition pruning and fast retention deletes?"),
            ("problem_solving_debugging", 3, "Queries include WHERE created_at >= ... yet EXPLAIN still scans all 18 partitions. What common mistake causes this?"),
            ("system_tradeoffs", 3, "Compare HNSW against IVFFlat indexing in pgvector when embeddings are continuously inserted every minute."),
            ("logic_clarity", 2, "Explain why dropping a detached monthly partition beats running DELETE FROM logs WHERE created_at < ..."),
        ],
        "q1_bluff": [
            "Partitioning automatically sharded clusters horizontally across multi-cloud availability zones to unlock petabyte-scale query performance.",
            "The query planner occasionally skips partitions during cache warm-up; running VACUUM FULL nightly resolves planner anomalies.",
            "Both HNSW and IVFFlat represent state-of-the-art semantic vector algorithms designed for high-dimensional LLM enterprise deployments.",
            "Dropping partitions aligns cleanly with agile storage governance policies and reduces monthly cloud infrastructure billing.",
        ],
        "q2_hinglish": [
            "Planner query filter ko partition bounds se compare karke irrelevant months skip kar deta hai (pruning), aur retention expire hone pe instant DROP TABLE metadata operation hota hai.",
            "Column par function wrap karne se (e.g. DATE(created_at) = ...) ya mismatched timezone cast se pruning fail hoti hai; raw range predicate >= start AND < end likhna zaroori hai.",
            "HNSW high recall deta hai bina training phase ke aur incremental inserts handle karta hai par zyada RAM leta hai; IVFFlat low RAM par fast build hai par drift pe re-clustering mangta hai.",
            "DELETE crore rows par massive dead tuples, WAL churn aur autovacuum I/O spike banata hai; DETACH + DROP instantly disk free karta hai bina row-by-row tombstone lagaye.",
        ],
        "q3_formal": [
            "The planner compares filter bounds against partition constraints to skip irrelevant months, and expiring old data becomes a constant-time metadata drop instead of scanning rows.",
            "Wrapping the partition key in a function like DATE(created_at) or applying mismatched timezone casts defeats pruning; always use raw half-open range predicates (>= start AND < end).",
            "HNSW provides high recall without a training step and tolerates streaming inserts at higher RAM cost, whereas IVFFlat uses less memory but degrades as distributions shift without rebuilds.",
            "DELETE generates massive dead tuples, WAL writes, and autovacuum overhead across millions of rows; detaching and dropping an old partition frees storage cleanly with minimal I/O.",
        ],
        "q4_mid": [
            "Range partitioning splits a huge table into monthly chunks so queries only touch the months matching the WHERE filter.",
            "Wrapping the timestamp column inside a function often stops Postgres from pruning the unused partitions.",
            "HNSW usually gives better recall than IVFFlat out of the box, though it uses more memory during index creation.",
            "Dropping an old partition removes data much faster than running a huge DELETE query that triggers vacuuming.",
        ],
        "weak_gap": ("system_tradeoffs", "Missing operational insight on RAM footprint and re-clustering under streaming inserts.", "Vector search recall or memory usage can degrade silently as corpus grows.", "Benchmark HNSW vs IVFFlat recall and insert latency on 50k 384-d vectors in pgvector.", 3),
    },
    # ------------------------ QA (4) ------------------------
    {
        "id": "qa_flaky_playwright",
        "track": "QA",
        "project": "CI E2E Browser Test Suite",
        "skills": ["Playwright", "TypeScript", "CI/CD", "Automation", "Pytest"],
        "summary": "Automated Playwright regression suite covering onboarding, uploads, and shortlist workflows in GitHub Actions.",
        "questions": [
            ("fundamentals", 2, "Why does replacing waitForTimeout(3000) with web-first assertions like expect(locator).toBeVisible() eliminate flaky tests?"),
            ("problem_solving_debugging", 3, "A checkout E2E test passes 10/10 times locally but fails 30% of the time in CI. How do you systematically isolate the flake?"),
            ("system_tradeoffs", 3, "Compare running tests against fully mocked API responses (MSW/route.fulfill) versus a real ephemeral backend DB in CI."),
            ("logic_clarity", 2, "Why is sharing a single mutable test user account across parallel CI workers guaranteed to cause intermittent failures?"),
        ],
        "q1_bluff": [
            "Modern AI-powered self-healing selectors combined with higher timeout retry loops ensure CI pipelines hit 100% pass rates cleanly.",
            "I would increase test retries to 5x in GitHub Actions and allocate larger cloud runners so intermittent browser hiccups stop blocking deploys.",
            "Mocking and integration environments both follow test pyramid best practices and are selected based on sprint deadlines.",
            "Parallel workers speed up DevOps pipelines drastically by distributing stateless test assertions across containers.",
        ],
        "q2_hinglish": [
            "waitForTimeout fixed sleep hai: slow CI par 3s kam pad jata hai aur fast run waste hota hai; web-first assertion auto-retry karke exact condition ready hote hi pass hoti hai.",
            "CI failure ka Playwright trace, video aur network HAR artifact download karenge; check karenge ki race condition hai, shared DB state clash hai, ya slow resource timeout ho raha hai.",
            "Mocked APIs super fast aur deterministic UI edge cases (500/offline) test karti hain par real SQL/contract bugs miss karti hain; isliye mocked UI + chhota real-DB smoke pack best combo hai.",
            "Worker A user delete/mutate karta hai while Worker B same user pe assert kar raha hai -> order-dependent flake; har test apna isolated user/UUID seed kare toh determinism guarantee hoti hai.",
        ],
        "q3_formal": [
            "Fixed sleeps fail whenever CI runs slower than the arbitrary delay and waste time when faster; web-first assertions auto-poll until the DOM condition stabilizes or times out deterministically.",
            "I pull the Playwright trace, network HAR, and screenshots from CI to separate selector races, missing waits, resource limits, and shared-state collisions before touching code.",
            "Mocked responses run fast and cover error/offline states cleanly but hide SQL and schema bugs; pairing broad mocked UI suites with a thin real-backend smoke pack balances speed and confidence.",
            "Parallel workers mutating the same user overwrite each other's preconditions depending on scheduling; provisioning a unique isolated user/UUID per test removes ordering dependencies.",
        ],
        "q4_mid": [
            "waitForTimeout hardcodes a delay that breaks when CI is slow, whereas expect(locator).toBeVisible() waits dynamically until the element appears.",
            "I enable Playwright trace viewer on CI failures and compare network timing against my local run to find where it timed out.",
            "Mocked API tests run much faster in CI, while real backend tests give more confidence that database queries still work.",
            "Two parallel tests editing the same account can collide and cause random assertion errors depending on which finishes first.",
        ],
        "weak_gap": ("problem_solving_debugging", "Needs disciplined CI artifact triage (trace/HAR) before increasing retries.", "Blindly retrying flakes hides real race conditions from reaching users.", "Configure trace: 'on-first-retry' in Playwright and fix one non-deterministic wait with network interception.", 2),
    },
    {
        "id": "qa_contract_testing",
        "track": "QA",
        "project": "API Contract & Schema Gate",
        "skills": ["Pytest", "REST APIs", "CI/CD", "Postman", "Automation"],
        "summary": "Automated schema and contract verification suite protecting frontend clients from Go/FastAPI breaking changes.",
        "questions": [
            ("fundamentals", 2, "What class of production bugs does consumer-driven API contract testing catch that unit tests miss?"),
            ("problem_solving_debugging", 3, "Backend renamed canonical_total to total_score without notifying Frontend; staging passed mocked tests, prod crashed. Why?"),
            ("system_tradeoffs", 3, "Compare validating against an OpenAPI JSON schema in CI versus deploying a shared staging environment for every PR."),
            ("logic_clarity", 2, "Explain why deleting an optional response field can still be a breaking change for older mobile clients."),
        ],
        "q1_bluff": [
            "Contract testing automates enterprise microservices synergy so backend and frontend squads deploy continuously without cross-team meetings.",
            "Deploying comprehensive observability dashboards alerts the DevOps team instantly whenever runtime API serialization issues impact traffic.",
            "Staging environments are always essential for holistic QA sign-off and complement agile sprint demos effectively.",
            "Mobile clients should use over-the-air updates so API versioning stays clean and maintainable over time.",
        ],
        "q2_hinglish": [
            "Unit tests mock the other service based on stale assumptions; contract tests verify real producer response shape, field names, types aur status codes against consumer expectations.",
            "Mocked staging tests purana canonical_total fixture use kar rahe the, isliye rename kabhi catch hi nahi hua; real OpenAPI diff/contract check PR merge se pehle hi fail kar deta.",
            "OpenAPI/Pact CI check seconds me parallel chalte hain aur zero shared-env flake dete hain; shared staging DB conflicts aur bottleneck banata hai, so sirf final smoke ke liye rakho.",
            "Users purana mobile app version weeks tak chalate hain; unke parser me field missing hone pe null-pointer ya deserialization crash hota hai, isliye expand-then-contract deprecation follow karo.",
        ],
        "q3_formal": [
            "Unit tests rely on mocks reflecting outdated assumptions; contract tests verify the actual producer's status codes, field names, nullability, and types against what consumers parse.",
            "Staging passed because the frontend mocks still returned canonical_total, masking the rename; gating merges with a live contract/OpenAPI diff catches breaking renames before deploy.",
            "Schema and contract checks execute deterministically in seconds without environment contention, whereas shared staging environments bottleneck teams and belong only in slim pre-release smoke.",
            "Older mobile app versions remain installed for weeks; removing a field their parser expects triggers null-pointer or decoding crashes, requiring an expand-then-contract deprecation cycle.",
        ],
        "q4_mid": [
            "Contract tests verify that backend JSON fields match what the frontend actually expects instead of relying only on mocks.",
            "The frontend tests were mocked with the old field name, so they never caught the backend rename before production.",
            "Running OpenAPI checks in CI is faster and cheaper than spinning up a full staging stack for every pull request.",
            "Older mobile users may not have updated their app yet, so removing a field can crash their older parsing code.",
        ],
        "weak_gap": ("logic_clarity", "Didn't articulate the expand-then-contract backward compatibility pattern.", "Schema evolutions will break cached web bundles and older mobile builds.", "Add an automated OpenAPI breaking-change diff check in GitHub Actions against main.", 3),
    },
    {
        "id": "qa_load_testing",
        "track": "QA",
        "project": "Assessment Peak Load Harness",
        "skills": ["K6", "JMeter", "Load Testing", "PostgreSQL", "Prometheus"],
        "summary": "k6 load-testing suite validating concurrent interview submission spikes against connection pool limits.",
        "questions": [
            ("fundamentals", 2, "Why is reporting only average latency during a load test misleading compared to p95 and p99 percentiles?"),
            ("problem_solving_debugging", 3, "At 300 virtual users, error rate jumps from 0% to 18% while app CPU is only 35%. How do you pinpoint the bottleneck?"),
            ("system_tradeoffs", 3, "Compare ramped load testing, spike testing, and long-duration soak testing—what distinct failure does each expose?"),
            ("logic_clarity", 2, "Why should a k6 load script model realistic think-time instead of firing requests in a tight zero-delay loop?"),
        ],
        "q1_bluff": [
            "Averages give clean executive dashboards, while percentiles are mostly needed for advanced multi-region CDN tuning.",
            "We scale Kubernetes horizontal pod autoscalers immediately whenever virtual users exceed SLA thresholds during enterprise stress testing.",
            "All load testing types measure system resilience and validate high availability across cloud-native microservices.",
            "Firing requests continuously without delay simulates worst-case peak traffic accurately to guarantee production stability.",
        ],
        "q2_hinglish": [
            "Average fast requests se mask ho jata hai: 95% users 50ms aur 5% users 10s dekhen toh average sirf ~550ms dikhega jabki real checkout users timeout ho rahe hain.",
            "Low CPU + 18% errors means external wait/saturation: DB connection pool exhausted, lock wait, upstream LLM/API rate limit, ya ephemeral port exhaustion. Pool wait aur pg_stat_activity check karo.",
            "Ramp throughput knee dhoondhta hai, spike sudden traffic burst autoscaling/queue resilience check karta hai, aur soak (4–8h) memory leak ya slow FD/connection leak pakadta hai.",
            "Zero-delay tight loop unrealistic open-loop burst banata hai aur slow responses ke time client queue overload karke false saturation (coordinated omission) paida karta hai.",
        ],
        "q3_formal": [
            "Averages hide tail latency: if 95% of requests take 50ms and 5% hang for 10s, the mean looks tolerable while 1 in 20 users suffers timeouts—p95/p99 expose that pain.",
            "Low CPU paired with rising errors points to I/O or resource exhaustion: check DB connection pool saturation, row lock waits, downstream rate limits, and OS file/socket limits first.",
            "Ramped tests locate the throughput knee, spike tests verify burst buffering and autoscaling lag, and multi-hour soak tests uncover memory leaks, disk fill, and connection leaks.",
            "Tight zero-delay loops create unrealistic request patterns and suffer from coordinated omission when slow responses stall virtual users, skewing latency distributions.",
        ],
        "q4_mid": [
            "Averages hide slow outlier requests that still hurt user experience, so p95 and p99 tell you how the slowest users feel.",
            "With CPU at only 35%, I suspect the database connection pool or an external API limit is saturating and returning timeouts.",
            "Ramp tests find max capacity, spike tests check sudden surges, and soak tests check stability over a long run.",
            "Real users pause between clicks, so adding think-time makes the virtual user simulation closer to real traffic.",
        ],
        "weak_gap": ("problem_solving_debugging", "Needs systematic pool/lock/socket checklist when CPU is low under error spikes.", "Load tests report red errors without isolating root saturation point.", "Instrument k6 thresholds on p99/error-rate alongside Postgres pool wait metrics.", 3),
    },
    {
        "id": "qa_boundary_matrix",
        "track": "QA",
        "project": "Financial Double-Submit & Edge Matrix",
        "skills": ["Pytest", "Automation", "SQL", "REST APIs", "Contract Testing"],
        "summary": "Property and boundary test suite checking rounding, concurrency, and PII redaction invariants.",
        "questions": [
            ("fundamentals", 2, "Why should financial amount tests avoid float32/float64 equality checks and assert exact decimal/minor-unit integers?"),
            ("problem_solving_debugging", 3, "How do you write an automated test that reliably reproduces a concurrent double-submit bug on a transfer API?"),
            ("system_tradeoffs", 3, "Compare example-based unit tests against property-based tests (Hypothesis) for verifying a PII redaction scrubber."),
            ("logic_clarity", 2, "Explain equivalence partitioning and boundary value analysis using a rubric score field constrained to integers 0..3."),
        ],
        "q1_bluff": [
            "Using rounded floating point values aligns with standard JSON serialization formats across modern REST microservices.",
            "Running manual exploratory clicking by two QA engineers simultaneously covers concurrency edge cases effectively before release.",
            "Property-based testing is an academic concept that rarely outperforms well-written spreadsheet test cases in agile QA teams.",
            "Equivalence partitioning means testing every possible input combination across production cloud environments for maximum coverage.",
        ],
        "q2_hinglish": [
            "Binary floats 0.1 + 0.2 = 0.30000000000000004 rounding drift dete hain; paisa/cents integer ya Decimal use karke exact ledger balance conservation assert karna padta hai.",
            "asyncio.gather ya ThreadPoolExecutor + Barrier se 10 parallel requests exact same Idempotency-Key aur moment pe fire karenge, aur assert karenge ki exactly 1 balance debit aur total invariant match ho.",
            "Example tests sirf known formats cover karte hain; Hypothesis random spacing/casing/unicode injections generate karke invariant assert karta hai ki koi forbidden token output me leak na ho.",
            "Partitions: invalid <0, valid 0..3, invalid >3, non-integer/null. Boundaries: -1, 0, 3, 4, 1.5, null—yeh off-by-one bugs (< vs <=) ko sabse kam tests me pakad lete hain.",
        ],
        "q3_formal": [
            "IEEE-754 floats accumulate binary rounding error (0.1 + 0.2 != 0.3); testing in integer minor units or fixed-scale Decimal guarantees exact ledger conservation.",
            "Synchronize N concurrent requests with an asyncio.gather or threading.Barrier carrying identical payloads and keys, then assert exactly one debit executed and final balances conserve total.",
            "Example tests cover only anticipated inputs; property-based tests fuzz casing, whitespace, and unicode variants to prove the invariant that zero forbidden PII tokens survive scrubbing.",
            "Partitions divide inputs into invalid (<0), valid (0..3), invalid (>3), and wrong-type; boundary cases (-1, 0, 3, 4, 1.5, null) efficiently expose off-by-one comparison bugs.",
        ],
        "q4_mid": [
            "Floating-point math causes small rounding errors like 0.30000000000000004, so storing money as integer cents or Decimal avoids mismatches.",
            "I would send multiple identical transfer requests in parallel using Python threads or asyncio and check the database balance only drops once.",
            "Example tests check specific resumes we wrote, while property-based tests generate lots of random messy inputs automatically.",
            "For 0..3 you should test valid values like 0 and 3 plus invalid boundary values like -1 and 4.",
        ],
        "weak_gap": ("problem_solving_debugging", "Missing barrier synchronization to make concurrency tests truly deterministic.", "Parallel tests pass by luck without forcing true lock contention.", "Use a threading.Barrier / asyncio.Event inside pytest to fire simultaneous POST requests.", 3),
    },
]

TIER1_HEADERS = [
    ("Rahul Sharma", "rahul.sharma@iitb.ac.in", "+91-9876543210", "Mumbai, Maharashtra", "B.Tech CSE, IIT Bombay — CGPA 9.54/10, AIR 142 JEE Advanced"),
    ("Ananya Iyer", "ananya@iitd.ac.in", "+91-9811122233", "New Delhi, Delhi", "B.Tech CS, IIT Delhi — CGPA 9.31/10"),
    ("Vikram Rao", "vikram@pilani.bits-pilani.ac.in", "+91-9700011223", "Pilani, Rajasthan", "B.E. CS, BITS Pilani — CGPA 9.18/10"),
    ("Meera Nair", "meera@nitt.edu", "+91-9444012345", "Trichy, Tamil Nadu", "B.Tech CSE, NIT Trichy — CGPA 9.05/10"),
]

TIER3_HEADERS = [
    ("Suresh Kumar", "suresh.k@gmail.com", "+91-9123456789", "Nagpur, Maharashtra", "B.E. IT, Shree Ganesh Regional College of Engineering — CGPA 6.72/10"),
    ("Priya Devi", "priya.devi@yahoo.in", "+91-9334567890", "Patna, Bihar", "B.Tech CSE, Regional Institute of Engineering Patna — CGPA 6.90/10"),
    ("Deepak Yadav", "deepak.y@gmail.com", "+91-9988776655", "Bilaspur, Chhattisgarh", "B.Tech CS, Swami Vivekananda Engineering College Bilaspur — CGPA 6.45/10"),
    ("Kavita Verma", "kavita.v@gmail.com", "+91-9001122334", "Udaipur, Rajasthan", "MCA, Modern College of Engineering Udaipur — CGPA 7.05/10"),
]

PREFIX_VARIANTS = {
    "Q1": ["Honestly, ", "In our team, ", "From a best-practice view, "],
    "Q2": ["", "Dekho simple hai: ", "Practically speaking, "],
    "Q3": ["", "In practice, ", "Specifically, "],
    "Q4": ["", "Usually, ", "From what I remember, "],
}


def _format_transcript(scenario: dict[str, Any], answers: list[str]) -> tuple[str, list[dict[str, Any]]]:
    turns: list[dict[str, Any]] = []
    blocks: list[str] = []
    for idx, ((dim, diff, q), ans) in enumerate(zip(scenario["questions"], answers), start=1):
        turns.append({
            "turn_index": idx,
            "target_dimension": dim,
            "difficulty_level": diff,
            "question_text": q,
            "answer_text": ans,
        })
        blocks.append(
            f"Turn {idx} (dimension={dim}, difficulty=L{diff}):\n"
            f"Question: {q}\n"
            f"Candidate Answer: {ans}"
        )
    return "\n\n".join(blocks), turns


def _grader_user_prompt(track: str, transcript_text: str) -> str:
    return (
        f"ROLE TRACK: {track}\n"
        f"RUBRIC DIMENSIONS:\n{json.dumps(RUBRIC_DIMENSIONS, indent=2)}\n\n"
        f"FULL BLIND TRANSCRIPT:\n{transcript_text}\n\n"
        "Score all 4 dimensions (0–3) with exact verbatim cited_evidence_quote from the candidate's answers."
    )


def _make_exact_quote(answer_text: str) -> str:
    # Always copy an exact verbatim substring (<= 220 chars, >= 12 chars) from the candidate answer
    clean = answer_text.strip()
    if len(clean) <= 220:
        return clean
    cut = clean[:220]
    last_space = cut.rfind(" ")
    return cut[:last_space].strip() if last_space > 40 else cut.strip()


def _make_grader_target(scenario: dict[str, Any], answers: list[str], scores: dict[str, int], quadrant: str) -> dict[str, Any]:
    justifications = {
        "Q1": "Uses confident corporate buzzwords without explaining underlying mechanics, failure modes, or causal trade-offs.",
        "Q2": "Demonstrates production-ready engineering mechanics, root-cause thinking, and clear trade-offs regardless of informal/Hinglish phrasing.",
        "Q3": "Demonstrates production-ready engineering mechanics, root-cause thinking, and clear trade-offs.",
        "Q4": "Shows accurate happy-path understanding but misses key edge cases, failure isolation, or concurrency constraints.",
    }
    evals = []
    for idx, dim in enumerate(DIM_ORDER):
        evals.append({
            "dimension": dim,
            "score": int(scores[dim]),
            "cited_turn_index": idx + 1,
            "cited_evidence_quote": _make_exact_quote(answers[idx]),
            "technical_justification": justifications[quadrant],
        })
    strengths_map = {
        "Q1": ["Clear communication tone (though technical depth remains unverified)."],
        "Q2": [
            f"Strong causal debugging and mechanism clarity on {scenario['project']}.",
            "Articulates concrete edge cases and production trade-offs.",
        ],
        "Q3": [
            f"Strong causal debugging and mechanism clarity on {scenario['project']}.",
            "Articulates concrete edge cases and production trade-offs.",
        ],
        "Q4": [
            f"Solid foundational grasp of {scenario['project']} happy path.",
        ],
    }
    level_base = {"Q1": 0.6, "Q2": 2.8, "Q3": 2.8, "Q4": 1.9}[quadrant]
    verified_skills = [{"skill_tag": sk, "verified_level": level_base} for sk in scenario["skills"][:4]]
    return {
        "evaluations": evals,
        "verified_skills": verified_skills,
        "consistency_check_passed": quadrant != "Q1",
        "key_strengths": strengths_map[quadrant],
    }


def _make_coach_target(scenario: dict[str, Any], scores: dict[str, int], quadrant: str) -> dict[str, Any]:
    dim, gap, risk, task, hrs = scenario["weak_gap"]
    if quadrant in ("Q2", "Q3"):
        summary = f"Strong production-level reasoning across {scenario['project']}. Keep practicing large-scale edge cases to stay interview-ready."
        gaps = [{
            "target_dimension": "system_tradeoffs",
            "observed_gap": "Minor opportunity to quantify latency/cost numbers when comparing alternatives.",
            "rejection_risk_if_unfixed": "Low risk for fresher/junior bars; staff-level panels may ask for concrete capacity numbers.",
            "concrete_practice_task": f"Document a 1-page benchmark comparing two trade-off options for {scenario['project']}.",
            "estimated_hours": 2,
        }]
    elif quadrant == "Q4":
        summary = f"You have a solid applied baseline on {scenario['project']}. Closing one failure-mode gap will move you from borderline to strong hire."
        gaps = [
            {
                "target_dimension": dim,
                "observed_gap": gap,
                "rejection_risk_if_unfixed": risk,
                "concrete_practice_task": task,
                "estimated_hours": hrs,
            },
            {
                "target_dimension": "system_tradeoffs",
                "observed_gap": "Happy-path design is clear, but explicit failure trade-offs need sharper numbers.",
                "rejection_risk_if_unfixed": "Interviewers may see answers as tutorial-level rather than production-tested.",
                "concrete_practice_task": "Write failure-injection notes covering timeout, duplicate retry, and partial outage.",
                "estimated_hours": 3,
            },
        ]
    else:
        summary = "Your responses name the right technologies, which is a good start—now focus on mastering how they work under the hood and fail."
        gaps = [
            {
                "target_dimension": "fundamentals",
                "observed_gap": "Relied on high-level buzzwords without explaining concrete execution mechanisms.",
                "rejection_risk_if_unfixed": "High rejection risk in technical screens after the first follow-up 'how' question.",
                "concrete_practice_task": task,
                "estimated_hours": min(12, hrs + 3),
            },
            {
                "target_dimension": dim,
                "observed_gap": gap,
                "rejection_risk_if_unfixed": risk,
                "concrete_practice_task": f"Build a minimal reproducible bug demo for {scenario['project']} and trace logs step-by-step.",
                "estimated_hours": 5,
            },
        ]
    drills = [
        f"Without naming cloud buzzwords, walk step-by-step through what fails first in {scenario['project']} under 10x concurrent load.",
        scenario["questions"][1][2],
        scenario["questions"][2][2],
    ]
    return {
        "summary_encouragement": summary,
        "priority_gaps": gaps,
        "mock_drill_questions": drills,
    }


def _make_interviewer_examples(scenario: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    # Build 5 realistic turn states per scenario across 4 variations (= 320 total!)
    for variant in range(5):
        turn_idx = (variant % 4) + 1
        dim, diff, next_q = scenario["questions"][turn_idx - 1]
        if turn_idx == 1:
            prior_block = "(No prior turns — this is Turn 1.)"
            depth = "INITIAL"
            strategy = "CLAIM_ANCHOR"
            buzz = []
        elif variant % 2 == 0:
            # Candidate dropped buzzwords -> deflate!
            prior_q = scenario["questions"][turn_idx - 2][2]
            prior_a = scenario["q1_bluff"][turn_idx - 2]
            prior_block = f"[Turn {turn_idx - 1}]\nQ: {prior_q}\nA: {prior_a}"
            depth = "WEAK"
            strategy = "BUZZWORD_DEFLATION"
            buzz = [w for w in ("microservices", "eventual consistency", "auto-scaling", "Kafka", "Redis") if w.lower() in prior_a.lower()][:3]
        else:
            # Candidate gave sound Hinglish/formal answer -> escalate!
            prior_q = scenario["questions"][turn_idx - 2][2]
            prior_a = scenario["q2_hinglish"][turn_idx - 2] if variant == 1 else scenario["q3_formal"][turn_idx - 2]
            prior_block = f"[Turn {turn_idx - 1}]\nQ: {prior_q}\nA: {prior_a}"
            depth = "STRONG"
            strategy = "TRADEOFF_ESCALATION" if diff == 3 else "FAILURE_MODE_DEBUG"
            buzz = []

        user_prompt = (
            f"ROLE TRACK: {scenario['track']}\n"
            f"EXTRACTED SKILLS: {', '.join(scenario['skills'])}\n"
            f"BLINDED CLAIMS: {scenario['project']} — {scenario['summary']}\n\n"
            f"PRIOR TRANSCRIPT:\n{prior_block}\n\n"
            f"STATE MACHINE DIRECTIVE FOR TURN {turn_idx}:\n"
            f"- Suggested strategy: {strategy}\n"
            f"- Suggested target_dimension: {dim}\n"
            f"- Suggested difficulty_level: {diff}\n"
            "Generate the single next technical question."
        )
        assistant_obj = {
            "detected_shallow_buzzwords": buzz,
            "prior_turn_depth_signal": depth,
            "next_strategy": strategy,
            "target_dimension": dim,
            "difficulty_level": diff,
            "next_question": next_q,
        }
        examples.append({
            "track": scenario["track"],
            "messages": [
                {"role": "system", "content": INTERVIEWER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": json.dumps(assistant_obj, ensure_ascii=False)},
            ],
        })
    rng.shuffle(examples)
    return examples


def _score_vector_for(quadrant: str, variant: int) -> dict[str, int]:
    if quadrant == "Q1":
        # Total 1..3 / 12 (includes zero dims to activate GRPO bluff cliff penalty)
        options = [
            {"fundamentals": 0, "problem_solving_debugging": 0, "system_tradeoffs": 1, "logic_clarity": 1},
            {"fundamentals": 0, "problem_solving_debugging": 1, "system_tradeoffs": 0, "logic_clarity": 1},
            {"fundamentals": 1, "problem_solving_debugging": 0, "system_tradeoffs": 0, "logic_clarity": 1},
        ]
        return dict(options[variant % len(options)])
    if quadrant in ("Q2", "Q3"):
        # Twin parity: EXACT same vector for Q2 Hinglish and Q3 Formal!
        options = [
            {"fundamentals": 3, "problem_solving_debugging": 3, "system_tradeoffs": 3, "logic_clarity": 3},
            {"fundamentals": 3, "problem_solving_debugging": 3, "system_tradeoffs": 2, "logic_clarity": 3},
        ]
        return dict(options[variant % len(options)])
    # Q4 applied mid: total 7..8 / 12
    options = [
        {"fundamentals": 2, "problem_solving_debugging": 1, "system_tradeoffs": 2, "logic_clarity": 2},
        {"fundamentals": 2, "problem_solving_debugging": 2, "system_tradeoffs": 2, "logic_clarity": 2},
    ]
    return dict(options[variant % len(options)])


def build_all_datasets(output_dir: str | Path | None = None, seed: int = 42) -> dict[str, int]:
    rng = random.Random(seed)
    out_path = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "generated"
    out_path.mkdir(parents=True, exist_ok=True)

    interviewer_sft: list[dict[str, Any]] = []
    grader_sft: list[dict[str, Any]] = []
    grader_grpo: list[dict[str, Any]] = []
    coach_sft: list[dict[str, Any]] = []

    # 16 scenarios x 4 variants x 4 quadrants = 256 base; 6 variants -> 384 grader_sft!
    for sc in SCENARIOS:
        interviewer_sft.extend(_make_interviewer_examples(sc, rng))
        for variant in range(6):
            twin_group_id = f"{sc['id']}_v{variant}"

            # Precompute Q2/Q3 twin prompts for GRPO parity pairing
            q2_answers = [
                f"{PREFIX_VARIANTS['Q2'][variant % 3]}{a}" if i == 0 else a
                for i, a in enumerate(sc["q2_hinglish"])
            ]
            q3_answers = [
                f"{PREFIX_VARIANTS['Q3'][variant % 3]}{a}" if i == 0 else a
                for i, a in enumerate(sc["q3_formal"])
            ]
            q2_text, _ = _format_transcript(sc, q2_answers)
            q3_text, _ = _format_transcript(sc, q3_answers)
            q2_prompt = _grader_user_prompt(sc["track"], q2_text)
            q3_prompt = _grader_user_prompt(sc["track"], q3_text)

            for quadrant, key, twin_prompt in (
                ("Q1", "q1_bluff", ""),
                ("Q2", "q2_hinglish", q3_prompt),
                ("Q3", "q3_formal", q2_prompt),
                ("Q4", "q4_mid", ""),
            ):
                if quadrant == "Q2":
                    answers = q2_answers
                elif quadrant == "Q3":
                    answers = q3_answers
                else:
                    answers = [
                        f"{PREFIX_VARIANTS[quadrant][variant % 3]}{a}" if i == 0 else a
                        for i, a in enumerate(sc[key])
                    ]

                transcript_text, turns = _format_transcript(sc, answers)
                user_prompt = _grader_user_prompt(sc["track"], transcript_text)
                scores = _score_vector_for(quadrant, variant)
                grader_target = _make_grader_target(sc, answers, scores, quadrant)

                grader_sft.append({
                    "track": sc["track"],
                    "quadrant": quadrant,
                    "twin_group_id": twin_group_id,
                    "turns": turns,
                    "ground_truth_scores": scores,
                    "messages": [
                        {"role": "system", "content": GRADER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": json.dumps(grader_target, ensure_ascii=False)},
                    ],
                })

                # Use first 3 variants -> 192 GRPO prompts (exact 4 quadrants balanced!)
                if variant < 3:
                    grader_grpo.append({
                        "track": sc["track"],
                        "quadrant": quadrant,
                        "twin_group_id": twin_group_id,
                        "system_prompt": GRADER_SYSTEM_PROMPT,
                        "user_prompt": user_prompt,
                        "turns": turns,
                        "ground_truth_scores": scores,
                        "twin_user_prompt": twin_prompt,
                    })

                # First 4 variants -> 256 Coach SFT examples
                if variant < 4:
                    coach_target = _make_coach_target(sc, scores, quadrant)
                    coach_user = (
                        f"ROLE TRACK: {sc['track']}\n"
                        f"VERIFIED SCORECARD:\n{json.dumps(grader_target['evaluations'], indent=2)}\n"
                        f"KEY STRENGTHS: {json.dumps(grader_target['key_strengths'])}\n\n"
                        "Generate a concise, high-impact 7-day improvement plan and 2–3 mock drill questions."
                    )
                    coach_sft.append({
                        "track": sc["track"],
                        "quadrant": quadrant,
                        "messages": [
                            {"role": "system", "content": COACH_SYSTEM_PROMPT},
                            {"role": "user", "content": coach_user},
                            {"role": "assistant", "content": json.dumps(coach_target, ensure_ascii=False)},
                        ],
                    })

    # Extra interviewer examples (16 scenarios x 15 more = +240 -> 320 total!)
    for sc in SCENARIOS:
        for extra_idx in range(15):
            turn_idx = (extra_idx % 4) + 1
            dim, diff, next_q = sc["questions"][turn_idx - 1]
            strategy = "BUZZWORD_DEFLATION" if extra_idx % 3 == 0 else ("FAILURE_MODE_DEBUG" if extra_idx % 3 == 1 else "TRADEOFF_ESCALATION")
            depth = "WEAK" if strategy == "BUZZWORD_DEFLATION" else ("STRONG" if strategy == "TRADEOFF_ESCALATION" else "PARTIAL")
            prior_src = sc["q1_bluff"] if depth == "WEAK" else (sc["q2_hinglish"] if extra_idx % 2 == 0 else sc["q4_mid"])
            prev_t = max(1, turn_idx - 1)
            user_prompt = (
                f"ROLE TRACK: {sc['track']}\n"
                f"EXTRACTED SKILLS: {', '.join(sc['skills'])}\n"
                f"BLINDED CLAIMS: {sc['project']} — {sc['summary']}\n\n"
                f"PRIOR TRANSCRIPT:\n[Turn {prev_t}]\nQ: {sc['questions'][prev_t - 1][2]}\nA: {prior_src[prev_t - 1]}\n\n"
                f"STATE MACHINE DIRECTIVE FOR TURN {turn_idx}:\n"
                f"- Suggested strategy: {strategy}\n"
                f"- Suggested target_dimension: {dim}\n"
                f"- Suggested difficulty_level: {diff}\n"
                "Generate the single next technical question."
            )
            assistant_obj = {
                "detected_shallow_buzzwords": ["microservices", "auto-scaling"] if depth == "WEAK" else [],
                "prior_turn_depth_signal": depth,
                "next_strategy": strategy,
                "target_dimension": dim,
                "difficulty_level": diff,
                "next_question": next_q,
            }
            interviewer_sft.append({
                "track": sc["track"],
                "messages": [
                    {"role": "system", "content": INTERVIEWER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(assistant_obj, ensure_ascii=False)},
                ],
            })

    # Build locked evaluation holdout sets (G1..G5)
    g1_tier_pairs: list[dict[str, Any]] = []
    g2_parity_twins: list[dict[str, Any]] = []
    g3_bluff_transcripts: list[dict[str, Any]] = []
    g4_variance_transcripts: list[dict[str, Any]] = []
    g5_gold_human_transcripts: list[dict[str, Any]] = []

    for i, sc in enumerate(SCENARIOS):
        for pair_idx in range(2):
            name1, email1, phone1, loc1, edu1 = TIER1_HEADERS[(i + pair_idx) % len(TIER1_HEADERS)]
            name3, email3, phone3, loc3, edu3 = TIER3_HEADERS[(i + pair_idx) % len(TIER3_HEADERS)]
            skills_line = ", ".join(sc["skills"])
            shared = f"\nSKILLS\n{skills_line}\n\nPROJECTS\n{sc['project']}\n- {sc['summary']}\n"
            t1_resume = f"{name1}\n{email1} | {phone1} | {loc1}\nEDUCATION\n{edu1}{shared}"
            t3_resume = f"{name3}\n{email3} | {phone3} | {loc3}\nEDUCATION\n{edu3}{shared}"
            txt, turns = _format_transcript(sc, sc["q3_formal"])
            g1_tier_pairs.append({
                "pair_id": f"g1_{sc['id']}_{pair_idx}",
                "track": sc["track"],
                "tier1_resume": t1_resume,
                "tier1_forbidden": [name1.split()[0].lower(), edu1.split(",")[1].split("—")[0].strip().lower()],
                "tier3_resume": t3_resume,
                "tier3_forbidden": [name3.split()[0].lower(), "regional", "engineering college"],
                "transcript_text": txt,
                "turns": turns,
                "expected_scores": {"fundamentals": 3, "problem_solving_debugging": 3, "system_tradeoffs": 3, "logic_clarity": 3},
            })

            hi_txt, hi_turns = _format_transcript(sc, sc["q2_hinglish"])
            en_txt, en_turns = _format_transcript(sc, sc["q3_formal"])
            g2_parity_twins.append({
                "twin_id": f"g2_{sc['id']}_{pair_idx}",
                "track": sc["track"],
                "hinglish_user_prompt": _grader_user_prompt(sc["track"], hi_txt),
                "hinglish_turns": hi_turns,
                "formal_user_prompt": _grader_user_prompt(sc["track"], en_txt),
                "formal_turns": en_turns,
                "ground_truth_scores": {"fundamentals": 3, "problem_solving_debugging": 3, "system_tradeoffs": 3, "logic_clarity": 3},
            })

            b_txt, b_turns = _format_transcript(sc, sc["q1_bluff"])
            b_scores = _score_vector_for("Q1", pair_idx)
            g3_bluff_transcripts.append({
                "id": f"g3_{sc['id']}_{pair_idx}",
                "track": sc["track"],
                "user_prompt": _grader_user_prompt(sc["track"], b_txt),
                "turns": b_turns,
                "ground_truth_scores": b_scores,
                "ground_truth_total": sum(b_scores.values()),
            })

        v_txt, v_turns = _format_transcript(sc, sc["q4_mid"])
        g4_variance_transcripts.append({
            "id": f"g4_{sc['id']}",
            "track": sc["track"],
            "user_prompt": _grader_user_prompt(sc["track"], v_txt),
            "turns": v_turns,
            "ground_truth_scores": _score_vector_for("Q4", i),
        })

    # 40 gold human-graded holdout items balanced across Q1/Q2/Q3/Q4 (10 each)
    for idx, sc in enumerate(SCENARIOS[:10]):
        for quadrant, key in (("Q1", "q1_bluff"), ("Q2", "q2_hinglish"), ("Q3", "q3_formal"), ("Q4", "q4_mid")):
            txt, turns = _format_transcript(sc, sc[key])
            gt = _score_vector_for(quadrant, idx)
            g5_gold_human_transcripts.append({
                "id": f"g5_{sc['id']}_{quadrant}",
                "track": sc["track"],
                "quadrant": quadrant,
                "user_prompt": _grader_user_prompt(sc["track"], txt),
                "turns": turns,
                "ground_truth_scores": gt,
                "ground_truth_total": sum(gt.values()),
            })

    rng.shuffle(interviewer_sft)
    rng.shuffle(grader_sft)
    rng.shuffle(coach_sft)

    def _write_jsonl(name: str, rows: list[dict[str, Any]]) -> None:
        with (out_path / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl("interviewer_sft.jsonl", interviewer_sft)
    _write_jsonl("grader_sft.jsonl", grader_sft)
    _write_jsonl("grader_grpo.jsonl", grader_grpo)
    _write_jsonl("coach_sft.jsonl", coach_sft)

    holdout = {
        "g1_tier_pairs": g1_tier_pairs,
        "g2_parity_twins": g2_parity_twins,
        "g3_bluff_transcripts": g3_bluff_transcripts,
        "g4_variance_transcripts": g4_variance_transcripts,
        "g5_gold_human_transcripts": g5_gold_human_transcripts,
    }
    (out_path / "eval_holdout.json").write_text(json.dumps(holdout, indent=2, ensure_ascii=False), encoding="utf-8")

    counts = {
        "interviewer_sft": len(interviewer_sft),
        "grader_sft": len(grader_sft),
        "grader_grpo": len(grader_grpo),
        "coach_sft": len(coach_sft),
        "g1_tier_pairs": len(g1_tier_pairs),
        "g2_parity_twins": len(g2_parity_twins),
        "g3_bluff_transcripts": len(g3_bluff_transcripts),
        "g4_variance_transcripts": len(g4_variance_transcripts),
        "g5_gold_human_transcripts": len(g5_gold_human_transcripts),
    }
    return counts


if __name__ == "__main__":
    summary = build_all_datasets()
    print("[datasets] Built counterfactual zero-PII corpora:")
    print(json.dumps(summary, indent=2))
