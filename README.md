# AI Recruiting Copilot Agent

A CLI agent that takes a job description, runs five sequential LLM calls, self-validates outreach, and writes the required recruiting workflow to `output.json`.

## Setup

Requires Python 3.10+ and an OpenAI API key.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

`requirements.txt` intentionally has no third-party runtime packages because the app uses Python's standard library to call the OpenAI API over HTTPS.

## Run

Use the included sample JD:

```bash
python main.py
```

Or pipe in your own JD:

```bash
Get-Content jd.txt | python main.py
```

Optional hiring manager notes can be passed through an environment variable:

```bash
set HIRING_MANAGER_NOTES=Prioritize candidates from early-stage AI startups.
python main.py
```

If `OPENAI_API_KEY` is missing, the program exits with a clear error. There is no hardcoded fallback provider because the evaluation rubric requires real LLM calls.

## Pipeline

The agent runs these steps in order:

1. `extract_jd_signals`
2. `generate_search_strategy`
3. `generate_boolean_query`
4. `generate_outreach_message`
5. `generate_candidate_summary`

Each step makes its own API call through `complete_json(...)`. Step 4 has an explicit self-correction loop in `generate_outreach_message`: it validates that the message is under 300 characters and contains the exact JD phrase selected in Step 1. It retries up to three times and records every attempt in `pipeline_trace`.

## Guardrail

The Boolean query is a place where recruiting tools can accidentally encode bias or exclusionary sourcing behavior. After Step 3, the agent uses OpenAI's native function-calling interface to call `validate_boolean_query`, a local guardrail that checks for basic Boolean structure and a short list of risky terms such as `young`, `native speaker`, gendered terms, and `culture fit`. Syntax failures stop the pipeline. Risky terms are recorded as warnings in `pipeline_trace` so a recruiter can inspect the query before using it.

## Seniority Decision

If the JD has no clear seniority signal, the tool still chooses a practical sourcing range instead of returning `unknown`. The decision is documented inside `candidate_search_strategy.seniority` because sourcers need an actionable search target. For an internship, the tool uses an intern or early-career range tied to the JD's student requirement.

## Sample Run

Command:

```bash
python main.py
```

Terminal output from a real run:

```text
Step 1/5 extract_jd_signals
Step 2/5 generate_search_strategy
Step 3/5 generate_boolean_query
Step 4/5 generate_outreach_message
Step 5/5 generate_candidate_summary
Wrote output.json
{
  "candidate_search_strategy": {
    "target_backgrounds": [
      "Computer Science students",
      "Software Engineering students",
      "Information Technology students",
      "Related technical fields"
    ],
    "target_companies": [
      "Fast-moving startups",
      "Tech incubators",
      "Software development firms",
      "Innovative tech companies"
    ],
    "keywords": [
      "Full Stack Engineering",
      "Software Development",
      "Internship",
      "APIs",
      "Databases",
      "Coding Fundamentals",
      "Problem-solving",
      "Software Projects"
    ],
    "seniority": "Intern level (typically BS/MS students, 0-2 years experience). This range is chosen as the role is specifically for summer interns, indicating entry-level positions suitable for students."
  },
  "boolean_query": {
    "boolean_query": "(\"Computer Science\" OR \"Software Engineering\" OR \"Information Technology\" OR \"technical field\") AND (\"Fast-moving startup\" OR \"tech incubator\" OR \"software development firm\" OR \"innovative tech company\") AND (\"Full Stack Engineering\" OR \"Software Development\" OR \"Internship\" OR \"APIs\" OR \"Databases\" OR \"Coding Fundamentals\" OR \"Problem-solving\" OR \"Software Projects\") AND (Intern OR \"0-2 years experience\")"
  },
  "outreach_message": {
    "outreach_message": "Hi Alex, your backend projects impressed us! At OCBridge, you can: Work directly with founders and senior operators. Join us this summer to shape the future of hiring with our AI-driven platform, Hiring Copilot. Interested in making an impact?",
    "specific_detail": "Work directly with founders and senior operators",
    "character_count": 243,
    "attempts": 1
  },
  "candidate_summary": {
    "name": "Alex Johnson",
    "current_company": "Tech Innovators Inc.",
    "key_skills": [
      "Strong coding fundamentals",
      "Problem-solving skills",
      "Experience building software projects",
      "Familiarity with APIs",
      "Database management"
    ],
    "fit_reason": "Alex is a current Computer Science student with hands-on experience in backend projects, aligning well with the requirements for a Full Stack Engineering Summer Intern at a fast-moving startup.",
    "concerns": "Limited experience in front-end technologies may require additional training."
  },
  "pipeline_trace": [
    {
      "step": 1,
      "action": "extract_jd_signals",
      "attempt": 1,
      "result": "pass",
      "note": "Extracted JD signals."
    },
    {
      "step": 2,
      "action": "generate_search_strategy",
      "attempt": 1,
      "result": "pass",
      "note": "Generated sourcing strategy."
    },
    {
      "step": 3,
      "action": "generate_boolean_query",
      "attempt": 1,
      "result": "pass",
      "note": "Generated Boolean search query. Boolean query passed basic syntax and bias guardrail checks."
    },
    {
      "step": 4,
      "action": "generate_outreach_message",
      "attempt": 1,
      "result": "pass",
      "note": "Outreach passed self-validation."
    },
    {
      "step": 5,
      "action": "generate_candidate_summary",
      "attempt": 1,
      "result": "pass",
      "note": "Generated candidate summary card."
    }
  ]
}
```

## output.json

The repository includes `output.json` generated from the sample run above.

## Brief Write-Up

### What would I improve with another week?

I would add automated tests with mocked API responses, richer schema repair prompts, support for multiple model providers, and a small evaluator set of JDs to measure sourcing quality and outreach pass rates.

### What did I notice that was not explicitly stated?

The assignment evaluates whether the trace is believable, not just whether the final JSON is shaped correctly. That means each intermediate output needs to constrain the next step in a visible way, especially the exact JD phrase used by outreach validation.

### Why five steps instead of one?

The five-step design creates inspectable decisions. If Steps 1 and 2 were collapsed, the search strategy could invent target profiles without showing which JD signals caused them. That would make seniority choices, missing information, and personalization details harder to audit or correct.

### Which parts used AI and which required judgment?

AI is used for extraction, sourcing strategy, Boolean query writing, outreach drafting, and candidate summary generation. My judgment is in the pipeline boundaries, schema checks, retry criteria, failure behavior, seniority fallback, and the guardrail around biased Boolean search terms.
