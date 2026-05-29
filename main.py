"""AI Recruiting Copilot Agent.

This file intentionally keeps the whole assignment in one small CLI module:
- read a job description
- run five distinct LLM-backed pipeline steps
- validate each model response against the required schema
- retry outreach generation when it fails the assignment guardrails
- write the final structured payload to output.json
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional
from urllib import error, request


def load_dotenv(path: str = ".env") -> None:
    """Load simple KEY=VALUE pairs without adding a third-party dependency."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OUTPUT_PATH = "output.json"
MAX_OUTREACH_ATTEMPTS = 3
MIN_JD_CHARACTERS = 80

OUTREACH_EVALUATION_PROMPT = """
Evaluate the outreach_message against these criteria:
1. The message must be strictly under 300 characters.
2. The message must contain the exact specific_detail phrase extracted from the JD.
If either check fails, retry with the failure reason included in the next generation prompt.
"""


class PipelineError(Exception):
    """Raised for expected pipeline failures that should be shown cleanly to users."""

    pass


class OpenAIChatClient:
    """Small OpenAI Chat Completions client using only the Python standard library."""

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def complete_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """Call the model once and parse a JSON object response."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
        }
        raw = self._post(payload, context="OpenAI API")
        try:
            content = raw["choices"][0]["message"]["content"]
            return json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise PipelineError(f"Model returned malformed JSON content: {raw}") from exc

    def validate_boolean_query_with_function_call(self, boolean_query: str) -> Dict[str, Any]:
        """Use native tool calling for the assignment's bonus guardrail."""
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Call the validation tool for this Boolean sourcing query.",
                },
                {"role": "user", "content": boolean_query},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "validate_boolean_query",
                        "description": "Validate a recruiting Boolean query for basic syntax and biased sourcing terms.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "boolean_query": {
                                    "type": "string",
                                    "description": "The Boolean search query to validate.",
                                }
                            },
                            "required": ["boolean_query"],
                        },
                    },
                }
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "validate_boolean_query"},
            },
            "temperature": 0,
        }
        raw = self._post(payload, context="OpenAI tool-call")
        try:
            tool_calls = raw["choices"][0]["message"].get("tool_calls", [])
            if not tool_calls:
                raise PipelineError("Model did not call validate_boolean_query.")
            args = json.loads(tool_calls[0]["function"]["arguments"])
            return validate_boolean_query_tool(str(args["boolean_query"]))
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise PipelineError(f"OpenAI tool-call response was invalid: {exc}") from exc

    def _post(self, payload: Dict[str, Any], context: str) -> Dict[str, Any]:
        """Shared HTTP POST helper with consistent API error messages."""
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise PipelineError(f"{context} error {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise PipelineError(f"{context} request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise PipelineError(f"{context} request timed out.") from exc


def validate_boolean_query_tool(boolean_query: str) -> Dict[str, Any]:
    """Local Boolean-query guardrail exposed through OpenAI tool calling."""
    risky_terms = [
        "young",
        "native speaker",
        "male",
        "female",
        "recent graduate",
        "culture fit",
    ]
    lowered = boolean_query.lower()
    found = [term for term in risky_terms if f" {term} " in f" {lowered} "]
    has_boolean_operator = any(op in boolean_query for op in [" AND ", " OR "])
    has_grouping = "(" in boolean_query and ")" in boolean_query
    syntax_ok = has_boolean_operator and has_grouping
    return {
        "valid": syntax_ok,
        "warnings": found,
        "note": (
            f"Warning: Boolean query includes potentially biased terms: {', '.join(found)}."
            if found
            else "Boolean query passed basic syntax and bias guardrail checks."
        ),
    }


def read_jd() -> str:
    """Read a JD from stdin first, then sample_jd.txt for one-command local runs."""
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return piped
    if os.path.exists("sample_jd.txt"):
        with open("sample_jd.txt", "r", encoding="utf-8") as f:
            return f.read().strip()
    raise PipelineError("No JD provided. Pipe a JD into stdin or create sample_jd.txt.")


def get_llm_client() -> OpenAIChatClient:
    """Create the real LLM client; hardcoded fallback outputs are intentionally disallowed."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise PipelineError("OPENAI_API_KEY is required for real LLM calls. Set it, then run: python main.py")
    return OpenAIChatClient(api_key=api_key, model=MODEL)


def trace_entry(step: int, action: str, attempt: int, result: str, note: str = "") -> Dict[str, Any]:
    """Create one required pipeline_trace object."""
    return {"step": step, "action": action, "attempt": attempt, "result": result, "note": note}


def call_step(llm: OpenAIChatClient, action: str, system_prompt: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run one named pipeline step as one distinct LLM call."""
    user_prompt = f"ACTION: {action}\n\nINPUT JSON:\n{json.dumps(payload, indent=2)}"
    return llm.complete_json(system_prompt, user_prompt)


def require_keys(data: Dict[str, Any], action: str, keys: List[str]) -> None:
    """Fail fast when the model omits fields required by the assignment schema."""
    missing = [key for key in keys if key not in data]
    if missing:
        raise PipelineError(f"{action} returned malformed JSON; missing keys: {', '.join(missing)}")


def require_string_list(data: Dict[str, Any], action: str, key: str, min_items: int = 1) -> None:
    """Validate schema fields that must be lists of strings."""
    value = data.get(key)
    if not isinstance(value, list) or len(value) < min_items or not all(isinstance(item, str) for item in value):
        raise PipelineError(f"{action}.{key} must be a list of strings with at least {min_items} item(s).")


def validate_jd(jd: str) -> None:
    """Reject empty or obviously incomplete job descriptions."""
    if len(jd.strip()) < MIN_JD_CHARACTERS:
        raise PipelineError("Job Description is too short. Paste a complete JD or provide sample_jd.txt.")


def validate_jd_signals(signals: Dict[str, Any], jd: str) -> None:
    """Validate Step 1 output and ensure personalization text comes from the JD."""
    action = "extract_jd_signals"
    require_keys(
        signals,
        action,
        ["role_type", "required_skills", "seniority_indicators", "company_stage", "missing_information", "specific_detail"],
    )
    require_string_list(signals, action, "required_skills")
    require_string_list(signals, action, "seniority_indicators", min_items=0)
    require_string_list(signals, action, "missing_information", min_items=0)
    if not str(signals["specific_detail"]).strip():
        raise PipelineError("extract_jd_signals.specific_detail must be a non-empty exact JD phrase.")
    if str(signals["specific_detail"]).strip() not in jd:
        raise PipelineError("extract_jd_signals.specific_detail must be an exact phrase copied from the JD.")
    if len(str(signals["specific_detail"]).strip()) >= 80:
        raise PipelineError("extract_jd_signals.specific_detail must be under 80 characters.")


def validate_search_strategy(strategy: Dict[str, Any]) -> None:
    """Validate the required Candidate Search Strategy schema."""
    action = "generate_search_strategy"
    require_keys(strategy, action, ["target_backgrounds", "target_companies", "keywords", "seniority"])
    require_string_list(strategy, action, "target_backgrounds")
    require_string_list(strategy, action, "target_companies")
    require_string_list(strategy, action, "keywords")
    if not isinstance(strategy["seniority"], str) or not strategy["seniority"].strip():
        raise PipelineError("generate_search_strategy.seniority must be a non-empty string.")


def validate_boolean_query_schema(boolean_query: Dict[str, Any]) -> None:
    """Validate the required Boolean Search Query schema."""
    require_keys(boolean_query, "generate_boolean_query", ["boolean_query"])
    if not isinstance(boolean_query["boolean_query"], str) or not boolean_query["boolean_query"].strip():
        raise PipelineError("generate_boolean_query.boolean_query must be a non-empty string.")


def validate_candidate_summary(summary: Dict[str, Any]) -> None:
    """Validate the required Candidate Summary Card schema."""
    action = "generate_candidate_summary"
    require_keys(summary, action, ["name", "current_company", "key_skills", "fit_reason", "concerns"])
    require_string_list(summary, action, "key_skills", min_items=3)
    if len(summary["key_skills"]) > 5:
        raise PipelineError("generate_candidate_summary.key_skills must contain 3 to 5 skills.")
    for key in ["name", "current_company", "fit_reason", "concerns"]:
        if not isinstance(summary[key], str) or not summary[key].strip():
            raise PipelineError(f"generate_candidate_summary.{key} must be a non-empty string.")


def extract_jd_signals(llm: OpenAIChatClient, jd: str, notes: Optional[str]) -> Dict[str, Any]:
    """Step 1: extract structured hiring signals from the JD."""
    system_prompt = """
You are a recruiting analyst. Return JSON only.
Extract JD signals with keys:
role_type, required_skills, seniority_indicators, company_stage, missing_information, specific_detail.
specific_detail must be an exact phrase copied from the JD, under 80 characters, that can personalize outreach.
"""
    result = call_step(llm, "extract_jd_signals", system_prompt, {"job_description": jd, "hiring_manager_notes": notes})
    validate_jd_signals(result, jd)
    return result


def generate_search_strategy(llm: OpenAIChatClient, signals: Dict[str, Any]) -> Dict[str, Any]:
    """Step 2: convert JD signals into a sourcing strategy."""
    system_prompt = """
You are a sourcing strategist. Return JSON only with exactly:
target_backgrounds: list of strings
target_companies: list of strings
keywords: list of strings
seniority: string
If seniority is ambiguous, choose a practical range and explain the decision briefly in the seniority string.
"""
    result = call_step(llm, "generate_search_strategy", system_prompt, {"jd_signals": signals})
    validate_search_strategy(result)
    return result


def generate_boolean_query(llm: OpenAIChatClient, strategy: Dict[str, Any]) -> Dict[str, Any]:
    """Step 3: turn the sourcing strategy into a LinkedIn-style Boolean query."""
    system_prompt = """
You write sourcing Boolean searches. Return JSON only with exactly:
boolean_query: string
The query must be usable on LinkedIn or similar platforms.
"""
    result = call_step(llm, "generate_boolean_query", system_prompt, {"candidate_search_strategy": strategy})
    validate_boolean_query_schema(result)
    return result


def evaluate_outreach(message: str, specific_detail: str) -> Dict[str, Any]:
    """Self-check Step 4 output against the two required outreach criteria."""
    character_count = len(message)
    under_limit = character_count < 300
    contains_detail = specific_detail in message
    return {
        "pass": under_limit and contains_detail,
        "character_count": character_count,
        "under_300_characters": under_limit,
        "contains_specific_detail": contains_detail,
    }


def generate_outreach_message(
    llm: OpenAIChatClient,
    jd: str,
    signals: Dict[str, Any],
    strategy: Dict[str, Any],
    boolean_query: Dict[str, Any],
    pipeline_trace: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Step 4: generate outreach with a visible retry/self-correction loop."""
    action = "generate_outreach_message"
    specific_detail = str(signals.get("specific_detail", "")).strip()
    last_note = ""

    for attempt in range(1, MAX_OUTREACH_ATTEMPTS + 1):
        # Each retry includes the last failure reason so the model can correct itself.
        system_prompt = f"""
You are a startup recruiter writing concise candidate outreach. Return JSON only with exactly:
outreach_message: string
specific_detail: string

Hard requirements:
- outreach_message must be strictly under 300 characters.
- outreach_message must contain this exact JD phrase character-for-character: {specific_detail}
- tone must be personalized, startup-oriented, and not generic.
- use a candidate first name, not "Hi there".
- a safe passing structure is: "Hi Alex, your backend projects stood out. OCBridge offers: {specific_detail}. Want to build Hiring Copilot with us this summer?"

Evaluation prompt:
{OUTREACH_EVALUATION_PROMPT.strip()}

Self-correction context from prior attempt:
{last_note or "No prior attempt."}
"""
        result = call_step(
            llm,
            action,
            system_prompt,
            {
                "job_description": jd,
                "jd_signals": signals,
                "candidate_search_strategy": strategy,
                "boolean_query": boolean_query,
                "attempt": attempt,
            },
        )
        message = str(result.get("outreach_message", ""))
        require_keys(result, action, ["outreach_message", "specific_detail"])
        evaluation = evaluate_outreach(message, specific_detail)

        if evaluation["pass"]:
            pipeline_trace.append(trace_entry(4, action, attempt, "pass", "Outreach passed self-validation."))
            return {
                "outreach_message": message,
                "specific_detail": specific_detail,
                "character_count": evaluation["character_count"],
                "attempts": attempt,
            }

        failure_parts = []
        if not evaluation["under_300_characters"]:
            failure_parts.append(f"{evaluation['character_count']} characters, must be under 300")
        if not evaluation["contains_specific_detail"]:
            failure_parts.append(f"missing exact JD phrase: {specific_detail}")
        last_note = "; ".join(failure_parts)
        result_status = "retry" if attempt < MAX_OUTREACH_ATTEMPTS else "fail"
        pipeline_trace.append(trace_entry(4, action, attempt, result_status, last_note))

    return None


def generate_candidate_summary(
    llm: OpenAIChatClient,
    signals: Dict[str, Any],
    strategy: Dict[str, Any],
    boolean_query: Dict[str, Any],
    outreach: Dict[str, Any],
) -> Dict[str, Any]:
    """Step 5: create a mock candidate card using all prior pipeline context."""
    system_prompt = """
You create concise candidate summary cards. Return JSON only with exactly:
name: string
current_company: string
key_skills: list of 3 to 5 strings
fit_reason: string
concerns: string
Mock candidate data is acceptable, but the fit logic must use the prior context.
"""
    result = call_step(
        llm,
        "generate_candidate_summary",
        system_prompt,
        {
            "jd_signals": signals,
            "candidate_search_strategy": strategy,
            "boolean_query": boolean_query,
            "outreach_message": outreach,
        },
    )
    validate_candidate_summary(result)
    return result


def run_pipeline(jd: str, notes: Optional[str]) -> Dict[str, Any]:
    """Execute the required five-step pipeline in order and write output.json."""
    validate_jd(jd)
    llm = get_llm_client()
    pipeline_trace: List[Dict[str, Any]] = []

    print("Step 1/5 extract_jd_signals")
    signals = extract_jd_signals(llm, jd, notes)
    pipeline_trace.append(trace_entry(1, "extract_jd_signals", 1, "pass", "Extracted JD signals."))

    print("Step 2/5 generate_search_strategy")
    strategy = generate_search_strategy(llm, signals)
    pipeline_trace.append(trace_entry(2, "generate_search_strategy", 1, "pass", "Generated sourcing strategy."))

    print("Step 3/5 generate_boolean_query")
    boolean_query = generate_boolean_query(llm, strategy)
    guardrail_note = "Generated Boolean search query."
    # Bonus guardrail: use model-native function calling, then run local validation.
    guardrail = llm.validate_boolean_query_with_function_call(boolean_query["boolean_query"])
    if not guardrail["valid"]:
        raise PipelineError("Boolean query failed guardrail: missing Boolean operators or grouping.")
    guardrail_note = f"{guardrail_note} {guardrail['note']}"
    pipeline_trace.append(trace_entry(3, "generate_boolean_query", 1, "pass", guardrail_note))

    print("Step 4/5 generate_outreach_message")
    outreach = generate_outreach_message(llm, jd, signals, strategy, boolean_query, pipeline_trace)
    if outreach is None:
        # Assignment requires graceful exit if all outreach attempts fail validation.
        output = {
            "candidate_search_strategy": strategy,
            "boolean_query": boolean_query,
            "outreach_message": {
                "outreach_message": "",
                "specific_detail": str(signals.get("specific_detail", "")),
                "character_count": 0,
                "attempts": MAX_OUTREACH_ATTEMPTS,
            },
            "candidate_summary": {
                "name": "",
                "current_company": "",
                "key_skills": [],
                "fit_reason": "",
                "concerns": "Pipeline exited gracefully because outreach self-validation failed after 3 attempts.",
            },
            "pipeline_trace": pipeline_trace,
        }
        write_output(output)
        print("Pipeline failed gracefully: outreach self-validation failed after 3 attempts.")
        return output

    print("Step 5/5 generate_candidate_summary")
    summary = generate_candidate_summary(llm, signals, strategy, boolean_query, outreach)
    pipeline_trace.append(trace_entry(5, "generate_candidate_summary", 1, "pass", "Generated candidate summary card."))

    output = {
        "candidate_search_strategy": strategy,
        "boolean_query": boolean_query,
        "outreach_message": outreach,
        "candidate_summary": summary,
        "pipeline_trace": pipeline_trace,
    }
    write_output(output)
    return output


def write_output(output: Dict[str, Any]) -> None:
    """Persist the exact required top-level output object."""
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
        f.write("\n")


def main() -> None:
    """CLI entrypoint for `python main.py`."""
    try:
        jd = read_jd()
        notes = os.getenv("HIRING_MANAGER_NOTES")
        output = run_pipeline(jd, notes)
        print(f"Wrote {OUTPUT_PATH}")
        print(json.dumps(output, indent=2))
    except PipelineError as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
