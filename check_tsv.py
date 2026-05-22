#!/usr/bin/env python3
import argparse
import csv
import os
import sys
from typing import Optional


def is_missing(value: Optional[str]) -> bool:
	"""Return True if the value is considered missing: None, empty, or 'none' (case-insensitive)."""
	if value is None:
		return True
	text = str(value).strip()
	return text == "" or text.lower() == "none"


def set_csv_field_size_limit(user_limit: Optional[int]) -> None:
	"""
	Set the csv.field_size_limit to accommodate large fields.
	If user_limit is provided, use it. Otherwise, try sys.maxsize with overflow fallback.
	"""
	if user_limit is not None:
		csv.field_size_limit(int(user_limit))
		return
	limit = sys.maxsize
	while True:
		try:
			csv.field_size_limit(limit)
			return
		except OverflowError:
			limit = limit // 10
			if limit < 1024 * 1024:
				csv.field_size_limit(1024 * 1024)
				return


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Check a TSV file and count rows where the 'answer' field is empty or 'None'."
	)
	parser.add_argument("tsv_path", help="Path to the TSV file")
	parser.add_argument(
		"--column",
		"-c",
		default="answer",
		help="Name of the column to check (default: 'answer')",
	)
	parser.add_argument(
		"--encoding",
		default="utf-8",
		help="File encoding (default: utf-8)",
	)
	parser.add_argument(
		"--samples",
		type=int,
		default=0,
		help="Show up to N sample row numbers with missing values (default: 0)",
	)
	parser.add_argument(
		"--field-limit",
		type=int,
		default=None,
		help="Override csv.field_size_limit to handle very large fields",
	)
	args = parser.parse_args()

	if not os.path.exists(args.tsv_path):
		print(f"[Error] File not found: {args.tsv_path}", file=sys.stderr)
		sys.exit(1)

	total_rows = 0
	missing_rows = 0
	sample_row_numbers = []
	min_len: Optional[int] = None
	max_len: Optional[int] = None

	try:
		set_csv_field_size_limit(args.field_limit)
		with open(args.tsv_path, "r", encoding=args.encoding, newline="") as f:
			reader = csv.DictReader(f, delimiter="\t")
			if reader.fieldnames is None:
				print("[Error] TSV file appears to have no header row.", file=sys.stderr)
				sys.exit(2)
			if args.column not in reader.fieldnames:
				cols = ", ".join(reader.fieldnames)
				print(
					f"[Error] Column '{args.column}' not found. Available columns: {cols}",
					file=sys.stderr,
				)
				sys.exit(3)

			# Data lines start after header; DictReader yields from line 2 onwards.
			for row_index, row in enumerate(reader, start=2):
				total_rows += 1
				value = row.get(args.column)
				if is_missing(value):
					missing_rows += 1
					if len(sample_row_numbers) < args.samples:
						sample_row_numbers.append(row_index)
					continue
				text = str(value).strip()
				length = len(text)
				if min_len is None or length < min_len:
					min_len = length
				if max_len is None or length > max_len:
					max_len = length
	except UnicodeDecodeError as e:
		print(f"[Error] Unicode decode error with encoding '{args.encoding}': {e}", file=sys.stderr)
		sys.exit(4)
	except Exception as e:
		print(f"[Error] Failed to process file: {e}", file=sys.stderr)
		sys.exit(5)

	valid_rows = total_rows - missing_rows
	ratio = (missing_rows / total_rows * 100.0) if total_rows > 0 else 0.0

	print(f"File: {args.tsv_path}")
	print(f"Column checked: {args.column}")
	print(f"Total data rows: {total_rows}")
	print(f"Missing 'answer' rows: {missing_rows} ({ratio:.2f}%)")
	print(f"Valid rows: {valid_rows}")
	if valid_rows > 0:
		print(f"Shortest non-missing length: {min_len}")
		print(f"Longest non-missing length: {max_len}")
	else:
		print("Shortest non-missing length: N/A")
		print("Longest non-missing length: N/A")
	if sample_row_numbers:
		print(f"Sample missing row numbers (file line numbers): {sample_row_numbers}")


if __name__ == "__main__":
	main()

