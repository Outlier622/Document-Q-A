"""Resolve citations against retrieved text only. PDF pages and paragraphs are 1-based."""
from pathlib import PureWindowsPath


def sentences(text, splitter):
    start = 0
    for sep in splitter.finditer(text):
        if sep.start() > start:
            yield start, sep.start()
        start = sep.end()
    if start < len(text):
        yield start, len(text)


def location(source, start, end, kind):
    text = source["text"]
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    meta = source.get("metadata") or {}
    uid = source.get("document_id") or meta.get("document_id")
    name = source.get("filename") or meta.get("source")
    page = meta.get("page")
    if type(page) is not int or page < 1:
        page = None
    offset = meta.get("start_index")
    if type(offset) is not int or offset < 0 or not page:
        offset = None
    refs = []
    for span in meta.get("paragraphs") or []:
        if not isinstance(span, dict):
            continue
        a, b, number = span.get("start"), span.get("end"), span.get("paragraph")
        if (not page or type(number) is not int or number < 1 or type(a) is not int
                or type(b) is not int or not 0 <= a < b <= len(text)):
            continue
        lo, hi = max(a, start), min(b, end)
        if lo < hi and text[lo:hi].strip():
            refs.append(dict(paragraph=number, paragraph_id=span.get("paragraph_id"),
                             section=span.get("section"), quote=text[lo:hi],
                             page_start=offset+lo if offset is not None else None,
                             page_end=offset+hi if offset is not None else None))
    return dict(citation=source.get("citation"), excerpt_id=source.get("excerpt_id"),
                document_id=uid, filename=PureWindowsPath(name).name if name else None,
                chunk_id=meta.get("chunk_id"), page=page, paragraphs=refs, match_type=kind,
                quote=text[start:end], chunk_start=start, chunk_end=end,
                page_start=offset+start if offset is not None else None,
                page_end=offset+end if offset is not None else None,
                precision="paragraph" if refs else "page" if page else "excerpt")


def distinct(matches, limit=3):
    """Do not count identical page spans twice when chunk windows overlap."""
    result, seen = [], set()
    for item in matches:
        if item["document_id"] and item["page_start"] is not None:
            key = (item["document_id"], item["page"], item["page_start"], item["page_end"])
            if key in seen:
                continue
            seen.add(key)
        result.append(item)
        if len(result) == limit:
            break
    return result
