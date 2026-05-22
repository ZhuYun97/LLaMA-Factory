#!/usr/bin/env python3
"""
Utility for extracting the final answer from JSON or JSONL datasets.

Priority of extraction rules for each record:
1. Return the innermost content within the last ``\\boxed{...}`` occurrence.
2. If no ``\\boxed{}`` wrapper exists, return the content inside the last
   ``<answer>...</answer>`` tag pair.
3. If neither is present, fall back to the original answer text (stripped).

The script overwrites the ``answer`` field of each record with the extracted
value and also stores the same value under the ``extracted_answer`` key.
Input can be either a JSON file (single object or
list of objects) or a JSON Lines (JSONL) file. For JSON input, the entire
structure is loaded into memory. JSONL is processed line by line to keep the
memory footprint small.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Iterator, List, Mapping, MutableMapping, Sequence, Union


BOXED_PREFIX = r"\boxed{"
ANSWER_PATTERN = re.compile(
    r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL | re.MULTILINE
)


def extract_from_boxed(text: str) -> str | None:
    """Extract the content of the last ``\\boxed{...}`` occurrence."""
    start = text.rfind(BOXED_PREFIX)
    if start == -1:
        return None

    idx = start + len(BOXED_PREFIX)
    depth = 1
    buffer: List[str] = []

    while idx < len(text):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        buffer.append(char)
        idx += 1

    if depth != 0:
        # Unbalanced braces; treat as extraction failure
        return None

    return "".join(buffer).strip()


def extract_from_answer_tag(text: str) -> str | None:
    """Extract the content of the last ``<answer>...</answer>`` pair."""
    matches = list(ANSWER_PATTERN.finditer(text))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def extract_answer(raw_text: object) -> str:
    """
    Return the boxed answer, the answer tag contents, or the original text.

    ``raw_text`` can be any JSON-serializable type; it will be represented as
    a string before processing.
    """
    if raw_text is None:
        return ""

    text = str(raw_text)
    if not text:
        return ""

    boxed = extract_from_boxed(text)
    if boxed is not None:
        return boxed

    answer_tag = extract_from_answer_tag(text)
    if answer_tag is not None:
        return answer_tag

    return text.strip()


def load_json(path: Path) -> Union[MutableMapping[str, object], List[object]]:
    """Load a JSON (non-JSONL) file into memory."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def iter_jsonl(path: Path) -> Iterator[MutableMapping[str, object]]:
    """Yield objects from a JSON Lines file."""
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if isinstance(obj, MutableMapping):
                    yield obj
                else:
                    raise ValueError("JSON object is not a mapping.")
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc


def write_json(path: Path, data: Union[Mapping[str, object], Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_jsonl(path: Path, records: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            json.dump(record, file, ensure_ascii=False)
            file.write("\n")


def determine_mode(path: Path) -> str:
    if path.suffix.lower() == ".jsonl":
        return "jsonl"
    if path.suffix.lower() == ".json":
        return "json"
    # Fallback: sniff by attempting to parse as JSON; if that fails, assume JSONL.
    try:
        load_json(path)
        return "json"
    except json.JSONDecodeError:
        return "jsonl"


def process_json(
    data: Union[MutableMapping[str, object], List[object]]
) -> Union[MutableMapping[str, object], List[object]]:
    if isinstance(data, MutableMapping):
        answer = extract_answer(data.get("answer", ""))
        data["answer"] = answer
        # data["extracted_answer"] = answer
        return data

    if isinstance(data, list):
        processed: List[object] = []
        for item in data:
            if isinstance(item, MutableMapping):
                answer = extract_answer(item.get("answer", ""))
                item["answer"] = answer
                # item["extracted_answer"] = answer
            processed.append(item)
        return processed

    raise TypeError("Unsupported JSON structure; expected dict or list.")


def process_jsonl(path: Path) -> List[MutableMapping[str, object]]:
    processed: List[MutableMapping[str, object]] = []
    for record in iter_jsonl(path):
        answer = extract_answer(record.get("answer", ""))
        record["answer"] = answer
        # record["extracted_answer"] = answer
        processed.append(record)
    return processed


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract final answers from JSON/JSONL datasets by prioritizing "
            "the content inside \\boxed{...} (if present), otherwise the "
            "content inside <answer>...</answer>."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to the input JSON or JSONL file.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help=(
            "Destination path for the processed file. "
            "If omitted, updates are written to stdout."
        ),
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Force printing extracted answers to stdout instead of rewriting files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    input_path: Path = args.input

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    mode = determine_mode(input_path)

    if args.stdout:
        # Stream just the extracted answers to stdout.
        if mode == "json":
            data = load_json(input_path)
            processed = process_json(data)
            if isinstance(processed, MutableMapping):
                print(processed.get("extracted_answer", ""))
            else:
                for item in processed:
                    if isinstance(item, MutableMapping):
                        print(item.get("extracted_answer", ""))
            return 0

        for record in iter_jsonl(input_path):
            answer = extract_answer(record.get("answer", ""))
            print(answer)
        return 0

    if mode == "json":
        data = load_json(input_path)
        processed = process_json(data)
        if args.output:
            write_json(args.output, processed)
        else:
            write_json(input_path, processed)
        return 0

    processed = process_jsonl(input_path)
    if args.output:
        write_jsonl(args.output, processed)
    else:
        write_jsonl(input_path, processed)
    return 0


if __name__ == "__main__":
    sys.exit(main())


