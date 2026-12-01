"""Marks validation rows as checked, so you do not have to edit the CSV by hand.

Examples (run from the project root):
    python src/mark_checked.py validation_questions.csv --name nokwa --ok P01-P20
    python src/mark_checked.py validation_questions.csv --name Kaylee --ok P21,H01-H10,C01-C04,U01-U03,A01-A02
    python src/mark_checked.py validation_questions.csv --name nokwa --bad P05

--ok   rows you checked and agree with   (checked_by = name, agreed = yes)
--bad  rows you checked and DISAGREE with (checked_by = name, agreed = no)
Ranges like P01-P20 work within one letter. Rows marked 'no' must be fixed or deleted.
"""
import argparse
import csv
import re
import sys


def expand(spec):
    ids = []
    for part in filter(None, (p.strip() for p in (spec or "").split(","))):
        m = re.fullmatch(r"([A-Za-z]+)(\d+)-\1?(\d+)", part)
        if m:
            letters, a, b = m.group(1), int(m.group(2)), int(m.group(3))
            width = len(m.group(2))
            ids += [f"{letters}{n:0{width}d}" for n in range(a, b + 1)]
        else:
            ids.append(part)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_file")
    ap.add_argument("--name", required=True)
    ap.add_argument("--ok", default="")
    ap.add_argument("--bad", default="")
    args = ap.parse_args()

    ok, bad = set(expand(args.ok)), set(expand(args.bad))
    try:
        with open(args.csv_file, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
    except PermissionError:
        sys.exit("Cannot open the file. Close it in Excel / other programs and try again.")

    found = set()
    for r in rows:
        if r["id"] in ok:
            r["checked_by"], r["agreed"] = args.name, "yes"; found.add(r["id"])
        elif r["id"] in bad:
            r["checked_by"], r["agreed"] = args.name, "no"; found.add(r["id"])

    missing = (ok | bad) - found
    if missing:
        sys.exit(f"These ids are not in the file, nothing was changed: {sorted(missing)}")

    try:
        with open(args.csv_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    except PermissionError:
        sys.exit("Cannot save the file. Close it in Excel / other programs and try again.")

    checked = sum(1 for r in rows if r["agreed"] == "yes")
    print(f"Marked {len(found)} rows. Rows now checked and agreed: {checked} of {len(rows)}.")
    for r in rows:
        if r["agreed"] == "no":
            print("  DISAGREED, fix or delete:", r["id"], r["question"])


if __name__ == "__main__":
    main()
