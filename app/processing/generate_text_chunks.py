"""Split page-local text while retaining the source paragraphs of each chunk."""
from pathlib import Path
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config.configuration import Config
from app.processing.fixed_chunking import FixedSplitter
from app.processing.structure_chunking import StructureSplitter
from app.processing.pdf_extract import cached_layout

config = Config()
HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?\s+[A-Z][^\n]{0,95}|"
    r"第[一二三四五六七八九十百\d]+[章节篇].{0,80}|"
    r"(?i:abstract|introduction|methods?|results?|discussion|conclusions?|references))$"
)


def generate_text_chunks_from_pdf(pdf_path: str, cache_path: str, *, document_id=None,
                                  source_name=None, fixed: FixedSplitter | None = None,
                                  structure: StructureSplitter | None = None):
    if fixed and structure:
        raise ValueError("Choose only one splitter")
    text, layout, digest = cached_layout(pdf_path, cache_path)
    uid = document_id or digest
    first = layout["pages"][0].get("headings", [])
    filename = Path(source_name or pdf_path).name
    title = layout["title"] or (first[0] if first else Path(filename).stem)
    title_source = "metadata" if layout["title"] else "font" if first else "filename"
    bookmarks = {}
    for _, name, page in layout["toc"]:
        if page > 0:
            bookmarks.setdefault(page, []).append(name.strip())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "।", " ", ""], add_start_index=True)
    chunks = []
    offset = 0
    section = section_source = None
    for page, info in enumerate(layout["pages"], 1):
        raw = text[offset:offset + info["length"]]
        offset += info["length"] + 2
        if page in bookmarks and len(bookmarks[page]) == 1:
            section, section_source = bookmarks[page][0], "bookmark"
        spans, parts, pos = [], [], 0
        for block in raw.split("\n\n"):
            paragraph = " ".join(block.split())
            if not paragraph:
                continue
            heading = False
            if paragraph in bookmarks.get(page, []):
                heading = True
                section, section_source = paragraph, "bookmark"
            elif paragraph != title and (paragraph in info.get("headings", []) or
                                         HEADING.fullmatch(paragraph)):
                section, section_source = paragraph, "heading"
                heading = True
            index = len(parts) + 1
            spans.append(dict(paragraph=index, paragraph_id=f"{uid}:p{page}:b{index}",
                              start=pos, end=pos + len(paragraph),
                              section=section, section_source=section_source, heading=heading))
            parts.append(paragraph)
            pos += len(paragraph) + 2
        content = "\n\n".join(parts)
        cursor = 0
        if structure:
            windows = structure.split(content, spans)
        else:
            windows = fixed.split(content) if fixed else splitter.create_documents([content])
        for chunk in windows:
            start = chunk.metadata["start_index"]
            end = start + len(chunk.page_content)
            if start < 0 or content[start:end] != chunk.page_content:
                raise ValueError("Cannot locate chunk on page")
            while cursor < len(spans) and spans[cursor]["end"] <= start:
                cursor += 1
            refs = []
            for i in range(cursor, len(spans)):
                span = spans[i]
                if span["start"] >= end:
                    break
                refs.append({**span, "start": max(start, span["start"]) - start,
                             "end": min(end, span["end"]) - start})
            sections = list(dict.fromkeys(r["section"] for r in refs))
            chunk.metadata.update(source=filename, document_id=uid, title=title,
                                  title_source=title_source, page=page,
                                  section=sections[0] if len(sections) == 1 else None,
                                  paragraphs=refs, chunk_id=f"{uid}:p{page}:c{start}")
            chunks.append(chunk)
    return chunks
