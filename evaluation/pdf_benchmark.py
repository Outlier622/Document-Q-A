"""Local paired text extraction benchmark. Never export document text or paths."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pdfplumber


def legacy(path):
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            try:
                yield page.extract_text() or ""
            finally:
                page.close()


def measure(reader, path):
    start = perf_counter()
    pages = nonempty = chars = replacements = 0
    for text in reader(path):
        pages += 1
        nonempty += bool(text.strip())
        chars += sum(not c.isspace() for c in text)
        replacements += text.count("\ufffd")
    return dict(pages=pages, nonempty=nonempty, chars=chars, replacements=replacements,
                seconds=round(perf_counter() - start, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["legacy", "current"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    reader = legacy
    if args.engine == "current":
        from app.processing.pdf_extract import extract_pages
        reader = extract_pages
    seen = set()
    for path in sorted(args.folder.glob("*.pdf")):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest not in seen:
            seen.add(digest)
            print(json.dumps(dict(id=digest[:12], **measure(reader, path))), flush=True)


if __name__ == "__main__":
    main()
