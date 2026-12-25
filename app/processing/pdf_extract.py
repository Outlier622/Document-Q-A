"""Local digital PDF extraction, with page-level fallback and verified text cache."""
import hashlib
import json
import logging
import os
from contextlib import ExitStack
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import fitz
import pdfplumber

logger = logging.getLogger(__name__)
VERSION = "pdf-v3"


def ordered_blocks(blocks, width):
    """Read two separated columns between full-width blocks, otherwise use row order."""
    group = []

    def flush():
        left = [b for b in group if b[2] <= width / 2]
        right = [b for b in group if b[0] >= width / 2]
        if (min(len(left), len(right)) >= 2
                and min(b[0] for b in right) - max(b[2] for b in left) >= width * .025
                and all(sum(len(b[4].split()) for b in col) >= 12 for col in (left, right))
                and max(left[0][1], right[0][1]) < min(left[-1][3], right[-1][3])):
            return left + right
        return group

    for block in sorted(blocks, key=lambda b: (b[1], b[0])):
        if block[0] < width / 2 < block[2]:
            yield from flush()
            group.clear()
            yield block
        else:
            group.append(block)
    yield from flush()


def page_text(page, layout=None):
    # MuPDF can merge aligned left/right lines in a single block.
    width = page.cropbox.width
    blocks = []
    flags = fitz.TEXTFLAGS_DICT & ~(fitz.TEXT_PRESERVE_IMAGES | fitz.TEXT_PRESERVE_LIGATURES)
    for block in page.get_text("dict", flags=flags)["blocks"]:
        lines = block.get("lines", [])
        for line in lines:
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                blocks.append((*line["bbox"], text, block["number"], max(x["size"] for x in line["spans"])))
    ordered = list(ordered_blocks(blocks, width))
    if not ordered:
        return ""
    sizes = sorted(b[6] for b in ordered)
    body = sizes[(len(sizes) - 1) // 2]
    if layout is not None:
        layout["headings"] = [clean(b[4]) for b in ordered
                              if b[6] >= body * 1.18 and len(b[4]) <= 140]
    result = []
    previous = None
    for line in ordered:
        if previous is not None:
            same = line[5] == previous[5] and line[1] > previous[1] and line[6] == previous[6]
            result.append("\n" if same else "\n\n")
        result.append(line[4])
        previous = line
    return "".join(result)


def clean(text):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).replace("\u00ad", "").strip()


def quality(text):
    bad = text.count("\ufffd") + len(re.findall(r"\(cid:\d+\)", text))
    return (bool(text), -bad, len(text))


def extract_pages(path, layout=None):
    with ExitStack() as stack:
        doc = stack.enter_context(fitz.open(str(path)))
        if not doc.is_pdf or doc.needs_pass:
            raise ValueError("Expected an unlocked PDF")
        if layout is not None:
            layout.update(title=(doc.metadata.get("title") or "").strip(),
                          toc=doc.get_toc(), pages=[])
        fallback = None
        missing = images = 0
        for number, page in enumerate(doc, 1):
            try:
                info = {}
                text = clean(page_text(page, info))
            except (RuntimeError, ValueError):
                text = ""
            if not text or "\ufffd" in text or "(cid:" in text:
                try:
                    if fallback is None:
                        fallback = stack.enter_context(pdfplumber.open(path))
                    alt = fallback.pages[number - 1]
                    try:
                        other = clean(alt.extract_text() or "")
                    finally:
                        alt.close()
                    text = max(text, other, key=quality)
                except Exception as exc:
                    logger.warning("Fallback failed on page %d (%s)", number, type(exc).__name__)
            missing += not text
            if not text and page.get_image_info():
                images += 1
            if layout is not None:
                info["length"] = len(text)
                layout["pages"].append(info)
            yield text
        if missing:
            logger.warning("%d pages without extractable text (%d contain images)", missing, images)


def atomic_write(path, data):
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    name = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def cached_layout(pdf_path, cache_path):
    source, target = Path(pdf_path), Path(cache_path)
    stamp = target.with_name(target.name + ".sha256")
    if source.resolve() in (target.resolve(), stamp.resolve()):
        raise ValueError("Cache path conflicts with PDF")
    hasher = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()

    def signature(data, layout):
        payload = json.dumps(layout, sort_keys=True).encode()
        return f"{VERSION} {digest} {hashlib.sha256(data + payload).hexdigest()}"

    if target.is_file() and stamp.is_file():
        data = target.read_bytes()
        try:
            entry = json.loads(stamp.read_bytes())
            layout = entry["layout"]
            if entry["signature"] == signature(data, layout):
                return data.decode("utf8"), layout, digest
        except (ValueError, TypeError, KeyError):
            pass  # Legacy or interrupted write. Rebuild from the PDF.
    layout = {}
    text = "\n\n".join(extract_pages(source, layout))
    if not text.strip():
        raise ValueError("No extractable text in PDF. Scanned documents require OCR.")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf8")
    atomic_write(target, data)
    atomic_write(stamp, json.dumps(dict(signature=signature(data, layout), layout=layout)).encode())
    return text, layout, digest


def cached_text(pdf_path, cache_path):
    return cached_layout(pdf_path, cache_path)[0]
