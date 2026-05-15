from __future__ import annotations

import json


DEFAULT_AGENT_RESPONSE_FORMAT = "json"
AGENT_RESPONSE_FORMATS = {"json", "yaml"}


def normalize_agent_response_format(value: object) -> str:
    text = str(value or DEFAULT_AGENT_RESPONSE_FORMAT).strip().lower()
    if text == "yml":
        text = "yaml"
    return text if text in AGENT_RESPONSE_FORMATS else DEFAULT_AGENT_RESPONSE_FORMAT


def prompt_with_response_format(prompt: str, agent_response_format: str) -> str:
    if normalize_agent_response_format(agent_response_format) == "yaml":
        return (
            prompt
            + "\n\nReturn one YAML mapping only. No markdown.\n"
            + "Use top-level keys: message, target_form, confidence, rows, missing, "
            + "notes, needs_form_change, form_change_reason.\n"
            + "Use rows: [] when there are no rows."
        )

    return prompt + "\n\nReturn one JSON object only. No markdown."


def parse_structured_response(content: str, agent_response_format: str) -> dict:
    text = strip_code_fence(content)
    try:
        return json.loads(text)
    except json.JSONDecodeError as json_exc:
        if normalize_agent_response_format(agent_response_format) != "yaml":
            raise ValueError(f"LLM returned non-JSON: {content[:300]}") from json_exc

    try:
        return parse_simple_yaml_mapping(text)
    except ValueError as yaml_exc:
        raise ValueError(f"LLM returned non-YAML: {content[:300]}") from yaml_exc


def strip_code_fence(content: str) -> str:
    text = content.strip()
    if not text.startswith("```"):
        return text

    lines = text.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def parse_simple_yaml_mapping(text: str) -> dict:
    lines = yaml_lines(text)
    data, index = parse_yaml_mapping(lines, 0, 0)
    if index < len(lines):
        raise ValueError("Unexpected YAML content.")
    return data


def yaml_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, raw.strip()))
    return lines


def parse_yaml_mapping(
    lines: list[tuple[int, str]],
    index: int,
    indent: int,
) -> tuple[dict, int]:
    data: dict = {}
    while index < len(lines):
        line_indent, text = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError("Unexpected indentation.")
        if text.startswith("-"):
            break

        key, value = split_yaml_key_value(text)
        if value == "":
            index += 1
            if index >= len(lines) or lines[index][0] <= line_indent:
                data[key] = {}
            elif lines[index][1].startswith("-"):
                data[key], index = parse_yaml_list(lines, index, lines[index][0])
            else:
                data[key], index = parse_yaml_mapping(lines, index, lines[index][0])
        else:
            data[key] = parse_yaml_scalar(value)
            index += 1
    return data, index


def parse_yaml_list(
    lines: list[tuple[int, str]],
    index: int,
    indent: int,
) -> tuple[list, int]:
    items: list = []
    while index < len(lines):
        line_indent, text = lines[index]
        if line_indent < indent:
            break
        if line_indent != indent or not text.startswith("-"):
            break

        value = text[1:].strip()
        if value == "":
            index += 1
            if index < len(lines) and lines[index][0] > line_indent:
                if lines[index][1].startswith("-"):
                    item, index = parse_yaml_list(lines, index, lines[index][0])
                else:
                    item, index = parse_yaml_mapping(lines, index, lines[index][0])
            else:
                item = None
        elif yaml_looks_like_key_value(value):
            key, scalar = split_yaml_key_value(value)
            item = {key: parse_yaml_scalar(scalar)}
            index += 1
            while index < len(lines) and lines[index][0] > line_indent:
                child_indent, child_text = lines[index]
                child_key, child_value = split_yaml_key_value(child_text)
                if child_value == "":
                    index += 1
                    if index < len(lines) and lines[index][0] > child_indent:
                        if lines[index][1].startswith("-"):
                            item[child_key], index = parse_yaml_list(lines, index, lines[index][0])
                        else:
                            item[child_key], index = parse_yaml_mapping(lines, index, lines[index][0])
                    else:
                        item[child_key] = {}
                else:
                    item[child_key] = parse_yaml_scalar(child_value)
                    index += 1
        else:
            item = parse_yaml_scalar(value)
            index += 1
        items.append(item)
    return items, index


def yaml_looks_like_key_value(text: str) -> bool:
    if ":" not in text:
        return False
    key = text.split(":", 1)[0].strip()
    return bool(key) and not any(char.isspace() for char in key)


def split_yaml_key_value(text: str) -> tuple[str, str]:
    if ":" not in text:
        raise ValueError("Expected key/value pair.")
    key, value = text.split(":", 1)
    key = key.strip().strip("\"'")
    if not key:
        raise ValueError("Expected key.")
    return key, value.strip()


def parse_yaml_scalar(value: str) -> object:
    text = value.strip()
    if text == "":
        return ""
    if text in {"[]", "[ ]"}:
        return []
    if text in {"{}", "{ }"}:
        return {}
    if text.lower() in {"null", "none", "~"}:
        return None
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    if text[0:1] in {"\"", "'"}:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text.strip("\"'")
    return text
