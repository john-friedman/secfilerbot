from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
from pathlib import Path


SCHEMA_DOC = Path(__file__).resolve().parent / "markdown" / "xml_schema.md"


class SchemaLookupError(ValueError):
    pass


class CsvReadError(ValueError):
    pass


class XmlConstructError(ValueError):
    pass


@dataclass(frozen=True)
class SchemaSection:
    title: str
    markdown: str
    aliases: tuple[str, ...]


def get_schema(query: str) -> str:
    return resolve_schema(query).markdown


def read_csv(content: str, row_limit: int = 3) -> str:
    columns, rows = parse_csv(content)
    if not columns:
        raise CsvReadError("CSV has no header row.")

    return _csv_preview(columns, rows[:row_limit])


def construct_xml_from_csv(content: str, form: str, mappings: list[dict]) -> tuple[str, list[dict]]:
    rows = rows_from_csv_mapping(content, mappings)
    if not rows:
        raise XmlConstructError("CSV mapping did not produce any secfiler rows.")

    try:
        from secfiler import construct_document

        xml = construct_document(rows, form)
    except Exception as exc:
        raise XmlConstructError(f"XML construction failed: {exc}") from exc

    return (xml.decode("utf-8") if isinstance(xml, bytes) else str(xml)), rows


def rows_from_csv_mapping(content: str, mappings: list[dict]) -> list[dict]:
    columns, csv_rows = parse_csv(content)
    if not columns:
        raise CsvReadError("CSV has no header row.")
    if not isinstance(mappings, list) or not mappings:
        raise XmlConstructError("construct_xml needs at least one mapping.")

    output: list[dict] = []
    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict):
            raise XmlConstructError(f"mapping {index} must be an object.")

        table = str(mapping.get("table") or "").strip()
        if not table:
            raise XmlConstructError(f"mapping {index} needs a table.")

        column_map = mapping.get("columns")
        if column_map is None:
            column_map = {}
        if not isinstance(column_map, dict):
            raise XmlConstructError(f"mapping {index} columns must be an object.")
        defaults = mapping.get("defaults")
        if not column_map and not isinstance(defaults, dict):
            raise XmlConstructError(f"mapping {index} needs columns or defaults.")

        unknown = [
            source
            for source in column_map.values()
            if isinstance(source, str) and source not in columns
        ]
        if unknown:
            raise XmlConstructError(
                f"mapping {index} references unknown CSV column(s): "
                + ", ".join(sorted(set(unknown)))
            )

        matches = _matching_rows(csv_rows, mapping.get("where"))
        source = str(mapping.get("source") or "each_row")
        if source == "first_non_empty":
            matches = _first_non_empty_rows(matches, column_map)
        elif source != "each_row":
            raise XmlConstructError(
                f"mapping {index} source must be first_non_empty or each_row."
            )

        for csv_row in matches:
            row = _mapped_row(table, column_map, csv_row, defaults)
            if len(row) > 1:
                output.append(row)

    return output


def parse_csv(content: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(StringIO(content))
    columns = [column for column in (reader.fieldnames or []) if column is not None]
    rows = [
        {column: _clean_cell(row.get(column)) for column in columns}
        for row in reader
    ]
    return columns, rows



def resolve_schema(query: str) -> SchemaSection:
    normalized = _normalize(query)
    if not normalized:
        raise SchemaLookupError("Choose a schema section first.")

    sections = load_schema_sections()
    alias_matches = [
        section
        for section in sections
        if normalized in {_normalize(alias) for alias in section.aliases}
    ]
    if len(alias_matches) == 1:
        return alias_matches[0]
    if len(alias_matches) > 1:
        raise SchemaLookupError(_ambiguous_message(query, alias_matches))

    contains_matches = [
        section
        for section in sections
        if any(normalized in _normalize(alias) for alias in section.aliases)
    ]
    if len(contains_matches) == 1:
        return contains_matches[0]
    if len(contains_matches) > 1:
        raise SchemaLookupError(_ambiguous_message(query, contains_matches))

    raise SchemaLookupError(
        f"Unknown schema section {query!r}. Try one of: "
        + ", ".join(list_schema_headings()[:12])
        + "."
    )


def list_schema_headings() -> list[str]:
    return [section.title for section in load_schema_sections()]


@lru_cache(maxsize=1)
def load_schema_sections(path: str | Path = SCHEMA_DOC) -> tuple[SchemaSection, ...]:
    text = Path(path).read_text(encoding="utf-8")
    matches = list(re.finditer(r"^##\s+(.+)$", text, flags=re.MULTILINE))
    sections: list[SchemaSection] = []

    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        title = match.group(1).strip()
        markdown = text[start:end].strip()
        sections.append(
            SchemaSection(
                title=title,
                markdown=markdown,
                aliases=_section_aliases(title, markdown),
            )
        )

    return tuple(sections)


def _section_aliases(title: str, markdown: str) -> tuple[str, ...]:
    aliases: list[str] = [title]
    for part in title.split(","):
        part = part.strip()
        if not part:
            continue
        aliases.extend([part, f"form {part}", f"forms {part}"])

    aliases.extend(re.findall(r"^-\s+`_table`:\s+`([^`]+)`", markdown, flags=re.MULTILINE))
    return tuple(dict.fromkeys(aliases))


def _normalize(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"\b(forms?|schema|section|table)\b", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def _ambiguous_message(query: str, matches: list[SchemaSection]) -> str:
    names = ", ".join(section.title for section in matches[:8])
    return f"Schema section {query!r} is ambiguous. Matches: {names}."


def _csv_preview(columns: list[str], rows: list[dict[str, str]]) -> str:
    lines = [
        "## CSV PREVIEW",
        "",
        "Columns:",
        ", ".join(f"`{column}`" for column in columns),
        "",
        f"First {len(rows)} rows:",
    ]

    if not rows:
        lines.append("(no data rows)")
        return "\n".join(lines)

    for index, row in enumerate(rows, start=1):
        lines.append(f"Row {index}:")
        for column in columns:
            lines.append(f"- `{column}`: {row[column]}")
    return "\n".join(lines)


def _clean_cell(value: object) -> str:
    text = "" if value is None else str(value)
    return text.strip()


def _matching_rows(rows: list[dict[str, str]], where: object) -> list[dict[str, str]]:
    if not where:
        return rows
    if not isinstance(where, dict):
        raise XmlConstructError("where must be an object.")
    return [
        row
        for row in rows
        if all(row.get(str(column), "") == _clean_cell(expected) for column, expected in where.items())
    ]


def _first_non_empty_rows(
    rows: list[dict[str, str]],
    column_map: dict,
) -> list[dict[str, str]]:
    for row in rows:
        if any(
            row.get(source, "") != ""
            for source in column_map.values()
            if isinstance(source, str)
        ):
            return [row]
    return []


def _mapped_row(
    table: str,
    column_map: dict,
    csv_row: dict[str, str],
    defaults: object,
) -> dict:
    row = {"_table": table}
    if isinstance(defaults, dict):
        for key, value in defaults.items():
            if value is not None and str(value) != "":
                row[str(key)] = value

    for target, source in column_map.items():
        if not isinstance(source, str):
            continue
        value = csv_row.get(source, "")
        if value != "":
            row[str(target)] = value
    return row
