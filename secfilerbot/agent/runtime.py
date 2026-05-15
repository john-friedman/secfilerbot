from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from typing import Iterator
from uuid import uuid4

from ..llm import LlmUnavailable, call_llm, resolve_model, stream_llm
from ..utils import (
    SchemaLookupError,
    XmlConstructError,
    load_schema_sections,
    parse_csv,
    resolve_schema,
    rows_from_csv_mapping,
)
from .prompt import CLASSIFIER_PROMPT, ROW_PROMPT
from .responses import (
    DEFAULT_AGENT_RESPONSE_FORMAT,
    normalize_agent_response_format,
    parse_structured_response,
    prompt_with_response_format,
)


PLACEHOLDER = "PLACEHOLDER"
MAX_TOOL_ROUNDS = 3


@dataclass(frozen=True)
class AgentConfig:
    model: str | None = None
    agent_response_format: str = DEFAULT_AGENT_RESPONSE_FORMAT


@dataclass
class SessionState:
    id: str
    target_form: str = ""
    schema: dict | None = None
    artifacts: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    mapping_plan: dict | None = None
    missing: list[str] = field(default_factory=list)
    xml: str = ""
    xml_error: str = ""


@dataclass
class FilingAgent:
    model: str | None = None
    sessions: dict[str, SessionState] = field(default_factory=dict)

    def chat(
        self,
        message: str,
        session_id: str | None = None,
        files: list[dict] | None = None,
        updates: list[dict] | None = None,
        model: str | None = None,
        config: dict | AgentConfig | None = None,
    ) -> dict:
        state = self._session(session_id)
        active_config = resolve_agent_config(config, model, self.model)
        trace = request_trace(state, message, files, updates)

        try:
            result = run_turn(
                state,
                message,
                files or [],
                active_config.model,
                trace,
                active_config.agent_response_format,
            )
        except (LlmUnavailable, SchemaLookupError, ValueError, csv.Error) as exc:
            result = error_result(state, str(exc), trace)

        return final_data(state, active_config, result, trace)

    def chat_stream(
        self,
        message: str,
        session_id: str | None = None,
        files: list[dict] | None = None,
        updates: list[dict] | None = None,
        model: str | None = None,
        config: dict | AgentConfig | None = None,
    ) -> Iterator[dict]:
        state = self._session(session_id)
        active_config = resolve_agent_config(config, model, self.model)
        trace = request_trace(state, message, files, updates)

        yield {
            "type": "stream_start",
            "label": "agent",
            "model": resolve_model(active_config.model),
        }

        try:
            result = yield from run_turn_stream(
                state,
                message,
                files or [],
                active_config.model,
                trace,
                active_config.agent_response_format,
            )
        except (LlmUnavailable, SchemaLookupError, ValueError, csv.Error) as exc:
            result = error_result(state, str(exc), trace)
            yield {"type": "error", "message": str(exc)}

        yield {
            "type": "final",
            "data": final_data(state, active_config, result, trace),
        }

    def _session(self, session_id: str | None) -> SessionState:
        if session_id and session_id in self.sessions:
            return self.sessions[session_id]
        state = SessionState(id=uuid4().hex)
        self.sessions[state.id] = state
        return state


def resolve_agent_config(
    config: dict | AgentConfig | None,
    model: str | None,
    default_model: str | None,
) -> AgentConfig:
    if isinstance(config, AgentConfig):
        return AgentConfig(
            model=config.model or model or default_model,
            agent_response_format=normalize_agent_response_format(config.agent_response_format),
        )

    config_data = config if isinstance(config, dict) else {}
    config_model = config_data.get("model")
    active_model = str(config_model or model or default_model or "").strip() or None
    return AgentConfig(
        model=active_model,
        agent_response_format=normalize_agent_response_format(
            config_data.get("agent_response_format")
            or config_data.get("llm_response_format")
            or config_data.get("response_format")
        ),
    )


def run_turn(
    state: SessionState,
    message: str,
    files: list[dict],
    model: str | None,
    trace: list[dict],
    agent_response_format: str = DEFAULT_AGENT_RESPONSE_FORMAT,
) -> dict:
    if not message.strip() and not files:
        raise ValueError("What would you like to do?")

    user_content = ingest_inputs(state, message, files, trace)
    state.messages.append({"role": "user", "content": user_content})

    explicit_form = extract_schema_query_from_text(message)
    if explicit_form:
        set_target_form(state, explicit_form, trace, source="user")

    if not state.target_form:
        inferred_form = infer_form_from_artifacts(state)
        if inferred_form:
            set_target_form(state, inferred_form, trace, source="artifacts")

    if not state.target_form:
        classified = classify_form(state, user_content, model, trace, agent_response_format)
        if classified.get("target_form"):
            set_target_form(state, classified["target_form"], trace, source="llm")
        else:
            state.missing = classified.get("missing") or ["Which SEC form should I use?"]
            assistant_message = classified.get("message") or "Which SEC form should I use?"
            state.messages.append({"role": "assistant", "content": assistant_message})
            return {
                "message": assistant_message,
                "usage": classified.get("usage") or {},
                "errors": [],
            }

    load_schema_for_state(state, trace)
    response = fill_rows(state, user_content, model, trace, agent_response_format)

    if should_change_form(state, response):
        set_target_form(state, response["target_form"], trace, source="llm_correction")
        load_schema_for_state(state, trace)
        response = fill_rows(state, user_content, model, trace, agent_response_format)

    apply_agent_response(state, response, trace)
    construct_xml_for_state(state, trace)
    assistant_message = display_message(state, response)
    state.messages.append({"role": "assistant", "content": assistant_message})
    return {
        "message": assistant_message,
        "usage": response.get("usage") or {},
        "errors": [state.xml_error] if state.xml_error else [],
    }


def run_turn_stream(
    state: SessionState,
    message: str,
    files: list[dict],
    model: str | None,
    trace: list[dict],
    agent_response_format: str = DEFAULT_AGENT_RESPONSE_FORMAT,
) -> Iterator[dict]:
    if not message.strip() and not files:
        raise ValueError("What would you like to do?")

    yield status_event("reading input")
    user_content = ingest_inputs(state, message, files, trace)
    state.messages.append({"role": "user", "content": user_content})

    explicit_form = extract_schema_query_from_text(message)
    if explicit_form:
        set_target_form(state, explicit_form, trace, source="user")

    if not state.target_form:
        inferred_form = infer_form_from_artifacts(state)
        if inferred_form:
            set_target_form(state, inferred_form, trace, source="artifacts")

    if not state.target_form:
        yield status_event("identifying schema")
        classified = yield from classify_form_stream(state, user_content, model, trace, agent_response_format)
        if classified.get("target_form"):
            set_target_form(state, classified["target_form"], trace, source="llm")
        else:
            state.missing = classified.get("missing") or ["Which SEC form should I use?"]
            assistant_message = classified.get("message") or "Which SEC form should I use?"
            state.messages.append({"role": "assistant", "content": assistant_message})
            return {
                "message": assistant_message,
                "usage": classified.get("usage") or {},
                "errors": [],
            }

    yield status_event(f"loading schema: {state.target_form}")
    load_schema_for_state(state, trace)
    yield status_event("asking model to fill rows")
    response = yield from fill_rows_stream(state, user_content, model, trace, agent_response_format)

    if should_change_form(state, response):
        set_target_form(state, response["target_form"], trace, source="llm_correction")
        yield status_event(f"loading schema: {state.target_form}")
        load_schema_for_state(state, trace)
        yield status_event("asking model to fill rows")
        response = yield from fill_rows_stream(state, user_content, model, trace, agent_response_format)

    apply_agent_response(state, response, trace)
    yield status_event("constructing xml")
    construct_xml_for_state(state, trace)
    assistant_message = display_message(state, response)
    state.messages.append({"role": "assistant", "content": assistant_message})
    return {
        "message": assistant_message,
        "usage": response.get("usage") or {},
        "errors": [state.xml_error] if state.xml_error else [],
    }


def status_event(message: str) -> dict:
    return {"type": "status", "message": message}


def ingest_inputs(
    state: SessionState,
    message: str,
    files: list[dict],
    trace: list[dict],
) -> str:
    parts = [message] if message.strip() else []
    for file in files:
        if not isinstance(file, dict):
            continue
        name = str(file.get("name") or "").strip()
        content = file.get("content")
        if not name or not isinstance(content, str):
            continue
        if is_csv_upload(name):
            artifact = remember_artifact(state, name, "csv", content, trace)
            parts.append(f"[Uploaded CSV stored as {artifact['id']}: {name}]")
        else:
            parts.append(file_context_block(name, content))

    return "\n\n".join(part for part in parts if part)


def remember_artifact(
    state: SessionState,
    name: str,
    kind: str,
    content: str,
    trace: list[dict],
) -> dict:
    existing = next((item for item in state.artifacts if item["name"] == name), None)
    if existing:
        artifact = {"id": existing["id"], "name": name, "kind": kind, "content": content}
        existing.update(artifact)
        action = "updated"
    else:
        artifact = {"id": next_artifact_id(state), "name": name, "kind": kind, "content": content}
        state.artifacts.append(artifact)
        action = "loaded"
    trace.append(
        {
            "type": "artifact",
            "action": action,
                "id": artifact["id"],
            "name": name,
            "kind": kind,
            "chars": len(content),
        }
    )
    return artifact


def is_csv_upload(name: str) -> bool:
    return name.lower().endswith(".csv")


def file_context_block(name: str, content: str) -> str:
    return f"[Uploaded file: {name}]\n{content}"


def set_target_form(
    state: SessionState,
    target_form: str,
    trace: list[dict],
    *,
    source: str,
) -> None:
    target_form = canonical_query(target_form)
    if not target_form:
        return
    if same_form(state.target_form, target_form):
        return

    prior = state.target_form
    state.target_form = target_form
    state.schema = None
    state.rows = []
    state.mapping_plan = None
    state.xml = ""
    state.xml_error = ""
    state.missing = []
    trace.append(
        {
            "type": "target_form",
            "source": source,
            "from": prior,
            "to": target_form,
        }
    )


def load_schema_for_state(state: SessionState, trace: list[dict]) -> None:
    if not state.target_form:
        raise SchemaLookupError("Choose a schema section first.")
    if state.schema and same_form(str(state.schema.get("query") or ""), state.target_form):
        return

    section = resolve_schema(state.target_form)
    title = section.title
    markdown = section.markdown
    canonical = canonical_form(title)

    state.target_form = canonical
    state.schema = {
        "title": title,
        "query": canonical,
        "markdown": markdown,
    }
    trace.append(
        {
            "type": "schema_loaded",
            "query": state.target_form,
            "title": title,
        }
    )


def classify_form(
    state: SessionState,
    message: str,
    model: str | None,
    trace: list[dict],
    agent_response_format: str,
) -> dict:
    response = call_llm(
        classifier_messages(state, message, agent_response_format),
        model=model,
        agent_response_format=agent_response_format,
    )
    parsed = parse_agent_response(response.content, response.usage, agent_response_format)
    trace.append(
        {
            "type": "llm_classify",
            "model": resolve_model(model),
            "agent_response_format": agent_response_format,
            "target_form": parsed.get("target_form"),
            "confidence": parsed.get("confidence"),
            "usage": parsed.get("usage") or {},
        }
    )
    return parsed


def classify_form_stream(
    state: SessionState,
    message: str,
    model: str | None,
    trace: list[dict],
    agent_response_format: str,
) -> Iterator[dict]:
    parsed = yield from stream_agent_response(
        classifier_messages(state, message, agent_response_format),
        model,
        agent_response_format,
    )
    trace.append(
        {
            "type": "llm_classify",
            "model": resolve_model(model),
            "agent_response_format": agent_response_format,
            "target_form": parsed.get("target_form"),
            "confidence": parsed.get("confidence"),
            "usage": parsed.get("usage") or {},
            "streamed": True,
        }
    )
    return parsed


def fill_rows(
    state: SessionState,
    message: str,
    model: str | None,
    trace: list[dict],
    agent_response_format: str,
) -> dict:
    tool_results: list[dict] = []
    total_usage: dict = {}
    parsed: dict = {}

    for round_index in range(MAX_TOOL_ROUNDS + 1):
        response = call_llm(
            row_messages(state, message, agent_response_format, tool_results),
            model=model,
            agent_response_format=agent_response_format,
        )
        total_usage = merge_usage(total_usage, response.usage)
        parsed = parse_agent_response(response.content, total_usage, agent_response_format)
        trace_llm_rows(trace, model, agent_response_format, parsed, round_index)

        tool_requests = parsed.get("tool_requests") or []
        if not tool_requests:
            return parsed
        if round_index >= MAX_TOOL_ROUNDS:
            trace.append({"type": "tool_loop_stopped", "reason": "max_rounds", "requests": len(tool_requests)})
            return parsed

        tool_results.extend(execute_tool_requests(state, tool_requests, trace))

    return parsed


def fill_rows_stream(
    state: SessionState,
    message: str,
    model: str | None,
    trace: list[dict],
    agent_response_format: str,
) -> Iterator[dict]:
    tool_results: list[dict] = []
    total_usage: dict = {}
    parsed: dict = {}

    for round_index in range(MAX_TOOL_ROUNDS + 1):
        parsed = yield from stream_agent_response(
            row_messages(state, message, agent_response_format, tool_results),
            model,
            agent_response_format,
        )
        total_usage = merge_usage(total_usage, parsed.get("usage") or {})
        parsed["usage"] = total_usage
        trace_llm_rows(trace, model, agent_response_format, parsed, round_index, streamed=True)

        tool_requests = parsed.get("tool_requests") or []
        if not tool_requests:
            return parsed
        if round_index >= MAX_TOOL_ROUNDS:
            trace.append({"type": "tool_loop_stopped", "reason": "max_rounds", "requests": len(tool_requests)})
            return parsed

        yield status_event(f"running {len(tool_requests)} tool request(s)")
        tool_results.extend(execute_tool_requests(state, tool_requests, trace))

    return parsed


def trace_llm_rows(
    trace: list[dict],
    model: str | None,
    agent_response_format: str,
    parsed: dict,
    round_index: int,
    *,
    streamed: bool = False,
) -> None:
    item = {
        "type": "llm_rows",
        "model": resolve_model(model),
        "agent_response_format": agent_response_format,
        "round": round_index,
        "target_form": parsed.get("target_form"),
        "confidence": parsed.get("confidence"),
        "row_count": len(parsed.get("rows") or []),
        "operation_count": len(parsed.get("operations") or []),
        "tool_request_count": len(parsed.get("tool_requests") or []),
        "needs_form_change": parsed.get("needs_form_change", False),
        "usage": parsed.get("usage") or {},
    }
    if streamed:
        item["streamed"] = True
    trace.append(item)


def merge_usage(left: dict, right: dict) -> dict:
    result = dict(left or {})
    for key in ("cost", "prompt_tokens", "completion_tokens", "total_tokens"):
        result[key] = NumberOrZero(result.get(key)) + NumberOrZero((right or {}).get(key))
    return result


def NumberOrZero(value: object) -> float | int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0


def stream_agent_response(
    messages: list[dict],
    model: str | None,
    agent_response_format: str,
) -> Iterator[dict]:
    raw = ""
    usage: dict = {}
    for event in stream_llm(messages, model=model, agent_response_format=agent_response_format):
        if event.get("type") == "delta":
            text = str(event.get("text") or "")
            raw += text
            yield {"type": "delta", "text": text}
        elif event.get("type") == "usage":
            usage = event.get("usage") or {}

    return parse_agent_response(raw, usage, agent_response_format)


def classifier_messages(
    state: SessionState,
    message: str,
    agent_response_format: str,
) -> list[dict]:
    return [
        {"role": "system", "content": prompt_with_response_format(CLASSIFIER_PROMPT, agent_response_format)},
        {"role": "user", "content": json.dumps(context_payload(state, message))},
    ]


def row_messages(
    state: SessionState,
    message: str,
    agent_response_format: str,
    tool_results: list[dict] | None = None,
) -> list[dict]:
    return [
        {"role": "system", "content": prompt_with_response_format(ROW_PROMPT, agent_response_format)},
        {"role": "user", "content": json.dumps(context_payload(state, message, tool_results))},
    ]


def context_payload(
    state: SessionState,
    message: str,
    tool_results: list[dict] | None = None,
) -> dict:
    schema_catalog = schema_catalog_for_prompt()
    return {
        "latest_user_message": prompt_message(message),
        "target_form": state.target_form,
        "schema_context": state.schema,
        "current_rows": state.rows,
        "artifacts": [artifact_summary(artifact) for artifact in state.artifacts],
        "mapping_plan": state.mapping_plan,
        "available_tools": available_tools(),
        "tool_results": tool_results or [],
        "available_operations": available_operations(),
        "conversation": conversation_for_prompt(state),
        "schema_catalog": schema_catalog,
        "available_schema_headings": [item["title"] for item in schema_catalog],
    }


def conversation_for_prompt(state: SessionState) -> list[dict]:
    return [
        {
            "role": message.get("role"),
            "content": str(message.get("content") or ""),
        }
        for message in state.messages[-12:]
    ]


def prompt_message(message: str) -> str:
    return message


def available_operations() -> list[dict]:
    return [
        {
            "operation": "apply_mapping",
            "description": "Generate rows from a CSV artifact using mappings.",
            "required": ["artifact_id", "form", "mappings"],
        },
        {
            "operation": "update_mapping",
            "description": "Change one mapped field source, then regenerate rows.",
            "required": ["table", "field", "source"],
        },
        {
            "operation": "patch_rows",
            "description": "Edit current generated rows without changing the CSV mapping.",
            "required": ["selector", "updates"],
        },
    ]


def available_tools() -> list[dict]:
    return [
        {
            "tool": "preview_csv",
            "description": "Read selected CSV rows and optional columns.",
            "args": ["artifact_id", "columns", "limit", "where"],
        },
        {
            "tool": "distinct_values",
            "description": "List distinct non-empty values for one CSV column.",
            "args": ["artifact_id", "column", "limit"],
        },
    ]


def schema_catalog_for_prompt() -> list[dict]:
    return [
        {
            "title": section.title,
            "aliases": list(section.aliases),
        }
        for section in load_schema_sections()
    ]


def parse_agent_response(
    content: str,
    usage: dict,
    agent_response_format: str = DEFAULT_AGENT_RESPONSE_FORMAT,
) -> dict:
    data = parse_structured_response(content, agent_response_format)

    if not isinstance(data, dict):
        raise ValueError("LLM returned structured data that was not an object.")

    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("LLM response must include rows as a list.")

    missing = data.get("missing")
    if not isinstance(missing, list):
        missing = []

    return {
        "message": str(data.get("message") or ""),
        "target_form": canonical_query(str(data.get("target_form") or "")),
        "confidence": data.get("confidence") if data.get("confidence") in {"high", "medium", "low"} else "low",
        "rows": [row for row in rows if isinstance(row, dict)],
        "missing": [str(item) for item in missing if str(item).strip()],
        "notes": [str(item) for item in data.get("notes") or [] if str(item).strip()],
        "operations": [item for item in data.get("operations") or [] if isinstance(item, dict)],
        "tool_requests": [item for item in data.get("tool_requests") or [] if isinstance(item, dict)],
        "needs_form_change": bool(data.get("needs_form_change")),
        "form_change_reason": str(data.get("form_change_reason") or ""),
        "usage": usage,
    }


def should_change_form(state: SessionState, response: dict) -> bool:
    target_form = response.get("target_form") or ""
    if not response.get("needs_form_change") or not target_form:
        return False
    return not same_form(state.target_form, target_form)


def apply_agent_response(state: SessionState, response: dict, trace: list[dict]) -> None:
    operations = response.get("operations") or []
    if operations:
        apply_operations(state, operations, trace)
        state.missing = response.get("missing") or missing_from_rows(state.rows)
        trace.append(
            {
                "type": "agent_operations_applied",
                "operation_count": len(operations),
                "row_count": len(state.rows),
                "missing_count": len(state.missing),
            }
        )
        return

    apply_row_response(state, response, trace)


def apply_row_response(state: SessionState, response: dict, trace: list[dict]) -> None:
    rows = [dict(row) for row in response.get("rows") or [] if isinstance(row, dict)]
    state.rows = rows
    state.missing = response.get("missing") or missing_from_rows(rows)
    trace.append(
        {
            "type": "rows_updated",
            "form": state.target_form,
            "row_count": len(rows),
            "missing_count": len(state.missing),
        }
    )


def execute_tool_requests(
    state: SessionState,
    tool_requests: list[dict],
    trace: list[dict],
) -> list[dict]:
    results = []
    for index, request in enumerate(tool_requests, start=1):
        tool = str(request.get("tool") or request.get("operation") or request.get("name") or "").strip()
        if tool == "preview_csv":
            result = preview_csv_tool(state, request)
        elif tool == "distinct_values":
            result = distinct_values_tool(state, request)
        else:
            result = {
                "ok": False,
                "error": f"Unknown tool {tool or '(missing)'}.",
            }

        wrapped = {
            "tool": tool or "(missing)",
            "request_index": index,
            "request": request,
            "result": result,
        }
        results.append(wrapped)
        trace.append(
            {
                "type": "tool_result",
                "tool": wrapped["tool"],
                "ok": bool(result.get("ok")),
                "artifact_id": request.get("artifact_id"),
                "summary": tool_result_summary(result),
            }
        )
    return results


def preview_csv_tool(state: SessionState, request: dict) -> dict:
    artifact = find_artifact(state, str(request.get("artifact_id") or ""), kind="csv")
    if not artifact:
        return {"ok": False, "error": "CSV artifact not found."}

    try:
        columns, rows = parse_csv(str(artifact.get("content") or ""))
    except csv.Error as exc:
        return {"ok": False, "error": str(exc)}

    selected_columns = request.get("columns")
    if not isinstance(selected_columns, list) or not selected_columns:
        selected_columns = columns
    else:
        selected_columns = [str(column) for column in selected_columns if str(column) in columns]

    where = request.get("where")
    if isinstance(where, dict) and where:
        rows = [
            row
            for row in rows
            if all(row.get(str(column), "") == str(value) for column, value in where.items())
        ]

    limit = min(max(int_or_default(request.get("limit"), 10), 1), 50)
    return {
        "ok": True,
        "artifact_id": artifact["id"],
        "columns": columns,
        "rows": [
            {column: row.get(column, "") for column in selected_columns}
            for row in rows[:limit]
        ],
        "returned_rows": min(len(rows), limit),
        "total_matching_rows": len(rows),
    }


def distinct_values_tool(state: SessionState, request: dict) -> dict:
    artifact = find_artifact(state, str(request.get("artifact_id") or ""), kind="csv")
    column = str(request.get("column") or "").strip()
    if not artifact:
        return {"ok": False, "error": "CSV artifact not found."}
    if not column:
        return {"ok": False, "error": "column is required."}

    try:
        columns, rows = parse_csv(str(artifact.get("content") or ""))
    except csv.Error as exc:
        return {"ok": False, "error": str(exc)}
    if column not in columns:
        return {"ok": False, "error": f"Unknown column {column!r}.", "columns": columns}

    limit = min(max(int_or_default(request.get("limit"), 50), 1), 200)
    values = []
    seen = set()
    for row in rows:
        value = row.get(column, "")
        if value and value not in seen:
            seen.add(value)
            values.append(value)
            if len(values) >= limit:
                break
    return {"ok": True, "artifact_id": artifact["id"], "column": column, "values": values}


def tool_result_summary(result: dict) -> dict:
    if not result.get("ok"):
        return {"error": result.get("error")}
    for key in ("row_count", "returned_rows", "total_matching_rows", "total_lines"):
        if key in result:
            return {key: result[key]}
    if "matches" in result:
        return {"matches": len(result["matches"])}
    if "values" in result:
        return {"values": len(result["values"])}
    return {}


def int_or_default(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def apply_operations(
    state: SessionState,
    operations: list[dict],
    trace: list[dict],
) -> None:
    for operation in operations:
        name = str(operation.get("operation") or operation.get("type") or "").strip()
        if name == "apply_mapping":
            apply_mapping_operation(state, operation, trace)
        elif name == "update_mapping":
            update_mapping_operation(state, operation, trace)
        elif name == "patch_rows":
            patch_rows_operation(state, operation, trace)
        elif name == "construct_xml":
            trace.append({"type": "operation_skipped", "operation": name, "reason": "xml is always rebuilt"})
        else:
            trace.append({"type": "operation_skipped", "operation": name or "(missing)"})


def apply_mapping_operation(
    state: SessionState,
    operation: dict,
    trace: list[dict],
) -> None:
    artifact_id = str(operation.get("artifact_id") or "").strip()
    artifact = find_artifact(state, artifact_id)
    mappings = operation.get("mappings")
    form = canonical_query(str(operation.get("form") or state.target_form))

    if not artifact or artifact.get("kind") != "csv":
        trace.append({"type": "operation_failed", "operation": "apply_mapping", "error": "CSV artifact not found."})
        return
    if not isinstance(mappings, list) or not mappings:
        trace.append({"type": "operation_failed", "operation": "apply_mapping", "error": "mappings must be a list."})
        return

    if form:
        set_target_form(state, form, trace, source="mapping")
    state.mapping_plan = {
        "artifact_id": artifact["id"],
        "form": form,
        "mappings": [dict(item) for item in mappings if isinstance(item, dict)],
    }
    regenerate_rows_from_mapping(state, trace)


def update_mapping_operation(
    state: SessionState,
    operation: dict,
    trace: list[dict],
) -> None:
    plan = state.mapping_plan
    if not plan:
        artifact_id = str(operation.get("artifact_id") or "").strip()
        form = canonical_query(str(operation.get("form") or state.target_form))
        plan = {"artifact_id": artifact_id, "form": form, "mappings": []}
        state.mapping_plan = plan

    table = str(operation.get("table") or "").strip()
    field = str(operation.get("field") or "").strip()
    source = operation.get("source")
    if not table or not field or not isinstance(source, dict):
        trace.append({"type": "operation_failed", "operation": "update_mapping", "error": "table, field, and source are required."})
        return

    mapping = mapping_for_table(plan, table)
    source_type = str(source.get("type") or "column")
    if source_type == "constant":
        defaults = mapping.setdefault("defaults", {})
        if isinstance(defaults, dict):
            defaults[field] = source.get("value")
        columns = mapping.get("columns")
        if isinstance(columns, dict):
            columns.pop(field, None)
    else:
        column = str(source.get("name") or source.get("column") or source.get("value") or "").strip()
        if not column:
            trace.append({"type": "operation_failed", "operation": "update_mapping", "error": "column source needs a name."})
            return
        columns = mapping.setdefault("columns", {})
        if isinstance(columns, dict):
            columns[field] = column

    regenerate_rows_from_mapping(state, trace)


def patch_rows_operation(
    state: SessionState,
    operation: dict,
    trace: list[dict],
) -> None:
    selector = operation.get("selector") or {}
    updates = operation.get("updates") or {}
    if not isinstance(selector, dict) or not isinstance(updates, dict):
        trace.append({"type": "operation_failed", "operation": "patch_rows", "error": "selector and updates must be objects."})
        return

    count = 0
    for row in state.rows:
        if row_matches(row, selector):
            row.update(updates)
            count += 1
    trace.append({"type": "rows_patched", "count": count, "updates": sorted(str(key) for key in updates)})


def regenerate_rows_from_mapping(state: SessionState, trace: list[dict]) -> None:
    plan = state.mapping_plan or {}
    artifact = find_artifact(state, str(plan.get("artifact_id") or ""))
    mappings = plan.get("mappings")
    form = canonical_query(str(plan.get("form") or state.target_form))
    if not artifact or artifact.get("kind") != "csv" or not isinstance(mappings, list):
        return

    try:
        state.rows = rows_from_csv_mapping(str(artifact.get("content") or ""), mappings)
    except (XmlConstructError, csv.Error) as exc:
        trace.append({"type": "mapping_regenerate_failed", "error": str(exc)})
        return

    if form:
        state.target_form = form
    state.missing = missing_from_rows(state.rows)
    trace.append(
        {
            "type": "mapping_regenerated",
            "artifact_id": artifact["id"],
            "form": form,
            "mapping_count": len(mappings),
            "row_count": len(state.rows),
        }
    )


def mapping_for_table(plan: dict, table: str) -> dict:
    mappings = plan.setdefault("mappings", [])
    for mapping in mappings:
        if isinstance(mapping, dict) and str(mapping.get("table") or "") == table:
            return mapping

    mapping = {"table": table, "columns": {}}
    mappings.append(mapping)
    return mapping


def row_matches(row: dict, selector: dict) -> bool:
    return all(row.get(str(key)) == value for key, value in selector.items())


def find_artifact(
    state: SessionState,
    artifact_id: str,
    *,
    kind: str | None = None,
) -> dict | None:
    if not artifact_id:
        for artifact in reversed(state.artifacts):
            if kind is None or artifact.get("kind") == kind:
                return artifact
        return None

    artifact = next((item for item in state.artifacts if item.get("id") == artifact_id), None)
    if not artifact:
        return None
    if kind is not None and artifact.get("kind") != kind:
        return None
    return artifact


def construct_xml_for_state(state: SessionState, trace: list[dict]) -> None:
    state.xml = ""
    state.xml_error = ""
    if not state.target_form or not state.rows:
        return

    try:
        from secfiler import construct_document

        xml = construct_document(state.rows, state.target_form)
    except Exception as exc:
        state.xml_error = f"XML construction failed: {exc}"
        trace.append({"type": "xml_construct_failed", "error": state.xml_error})
        return

    state.xml = xml.decode("utf-8") if isinstance(xml, bytes) else str(xml)
    trace.append(
        {
            "type": "xml_constructed",
            "form": state.target_form,
            "row_count": len(state.rows),
            "chars": len(state.xml),
        }
    )


def display_message(state: SessionState, response: dict) -> str:
    parts = [response.get("message") or f"Updated {len(state.rows)} row(s)."]
    if response.get("form_change_reason"):
        parts.append(response["form_change_reason"])

    if state.rows:
        parts.append(f"Rows: {len(state.rows)} for {state.target_form}.")

    missing = state.missing or missing_from_rows(state.rows)
    if missing:
        parts.append("Missing:\n" + "\n".join(f"- {item}" for item in missing[:20]))

    if state.xml_error:
        parts.append(state.xml_error)

    return "\n\n".join(part for part in parts if part)


def error_result(state: SessionState, message: str, trace: list[dict]) -> dict:
    trace.append({"type": "error", "message": message})
    return {"message": message, "usage": {}, "errors": [message]}


def request_trace(
    state: SessionState,
    message: str,
    files: list[dict] | None,
    updates: list[dict] | None,
) -> list[dict]:
    return [
        {
            "type": "request",
            "session_id": state.id,
            "message": message,
            "files": [file.get("name") for file in files or [] if isinstance(file, dict)],
            "updates_ignored": bool(updates),
        }
    ]


def final_data(
    state: SessionState,
    config: AgentConfig,
    result: dict,
    trace: list[dict],
) -> dict:
    return {
        "session_id": state.id,
        "message": result["message"],
        "model": resolve_model(config.model),
        "config": {
            "model": resolve_model(config.model),
            "agent_response_format": config.agent_response_format,
        },
        "usage": result.get("usage") or {},
        "trace": trace,
        "state": state_payload(state),
    }


def state_payload(state: SessionState) -> dict:
    return {
        "target_form": state.target_form,
        "schema_title": str((state.schema or {}).get("title") or ""),
        "artifacts": [artifact_summary(artifact) for artifact in state.artifacts],
        "mapping_plan": state.mapping_plan,
        "rows": state.rows,
        "missing": state.missing or missing_from_rows(state.rows),
        "xml": state.xml,
        "xml_error": state.xml_error,
    }


def artifact_summary(artifact: dict) -> dict:
    content = str(artifact.get("content") or "")
    summary = {
        "id": str(artifact.get("id") or ""),
        "name": str(artifact.get("name") or ""),
        "kind": str(artifact.get("kind") or ""),
        "chars": len(content),
    }
    if artifact.get("kind") == "csv":
        try:
            columns, rows = parse_csv(content)
        except csv.Error:
            columns, rows = [], []
        summary.update(
            {
                "columns": columns,
                "rows": len(rows),
                "sample_rows": rows[:3],
            }
        )
    return summary


def infer_form_from_artifacts(state: SessionState) -> str:
    for artifact in reversed(state.artifacts):
        content = str(artifact.get("content") or "")
        if artifact.get("kind") == "csv":
            form = infer_form_from_csv(content)
            if form:
                return form
        form = extract_schema_query_from_text(content)
        if form:
            return form
    return ""


def infer_form_from_csv(content: str) -> str:
    try:
        columns, rows = parse_csv(content)
    except csv.Error:
        return ""

    for row in rows:
        normalized_row = {normalize_name(key): value for key, value in row.items()}
        for key in ("DOCUMENTTYPE", "TRANSACTIONFORMTYPE", "SUBMISSIONTYPE", "FORM"):
            value = str(normalized_row.get(key) or "").strip()
            if value:
                return canonical_query(value)

    return ""


def extract_schema_query_from_text(message: str) -> str:
    heading = extract_schema_heading_from_text(message)
    if heading:
        return heading
    return extract_form_from_text(message)


def extract_schema_heading_from_text(message: str) -> str:
    text = message.strip()
    if not text:
        return ""

    first_line = text.splitlines()[0].strip()
    candidates = [first_line]
    if len(text) <= 120:
        candidates.append(text)

    sections = load_schema_sections()
    for candidate in candidates:
        normalized = normalize_name(candidate)
        if not normalized:
            continue
        for section in sections:
            for alias in section.aliases:
                if normalized == normalize_name(alias):
                    return section.title

    short_text = len(text) <= 120
    if short_text:
        normalized_candidates = {normalize_name(candidate) for candidate in candidates}
        words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", text)
        normalized_words = {normalize_name(word) for word in words}
        for section in sections:
            for alias in section.aliases:
                normalized_alias = normalize_name(alias)
                if normalized_alias in normalized_words:
                    return section.title
                if len(normalized_alias) >= 4 and any(
                    normalized_alias in normalized_candidate
                    for normalized_candidate in normalized_candidates
                ):
                    return section.title
    return ""


def extract_form_from_text(message: str) -> str:
    first_line = message.strip().splitlines()[0] if message.strip() else ""
    patterns = [
        r"\bform\s+([0-9]+[A-Z]?(?:-[A-Z]+)?)\b",
        r"\b(schedule\s+13[DG](?:/A)?)\b",
        r"\b(13F-HR(?:/A)?|13F-NT(?:/A)?)\b",
        r"^\s*([0-9]+[A-Z]?(?:-[A-Z]+)?)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, first_line, flags=re.IGNORECASE)
        if match:
            return canonical_query(match.group(1))
    return ""


def next_artifact_id(state: SessionState) -> str:
    ids = {artifact.get("id") for artifact in state.artifacts}
    index = 1
    while f"artifact_{index}" in ids:
        index += 1
    return f"artifact_{index}"


def canonical_query(value: str) -> str:
    text = value.strip().upper()
    text = re.sub(r"^FORM\s+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def canonical_form(title: str) -> str:
    return title.split(",", 1)[0].strip()


def same_form(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return normalize_name(left) == normalize_name(right)


def normalize_name(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", value.upper())


def missing_from_rows(rows: list[dict]) -> list[str]:
    missing: list[str] = []
    for row_index, row in enumerate(rows, start=1):
        table = str(row.get("_table") or f"row {row_index}")
        for key, value in row.items():
            if key == "_table":
                continue
            if is_placeholder(value):
                missing.append(f"{table}.{key}")
    return missing


def is_placeholder(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip().upper()
        return text in {"", PLACEHOLDER, "[MISSING]", "MISSING", "UNKNOWN"}
    return False