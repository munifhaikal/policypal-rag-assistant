"""Loads PDF and Word (.docx) files into the vector store.

Each chunk keeps its source file and location: the page for PDFs, the heading or section for Word files.
Uploading the same file name again replaces the earlier chunks.
"""
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag.store import collection_name, delete_collection, get_store

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


def load_pdf(path: Path, filename: str) -> List[Document]:
    """Extract text page-by-page from a PDF. Metadata stores source and 'page N'."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ValueError(
            f"Could not read PDF '{filename}'. The file may be empty or damaged."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0
        if not decrypted:
            raise ValueError(
                f"{filename} is password protected. Remove the password encryption and try again."
            )

    docs: List[Document] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "location": f"page {number}"},
                )
            )

    if not docs:
        raise ValueError(
            f"No text found in {filename}. It is probably a scanned document. OCR needed."
        )
    return docs


def _iter_docx_blocks(doc: DocxDocument):
    """Yield Paragraph and Table objects in document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _is_heading(paragraph: Paragraph) -> bool:
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    lowered = style_name.lower()
    return lowered.startswith("heading") or lowered in {"title", "subtitle"}


def _table_to_text(table: Table) -> str:
    rows: List[str] = []
    for row in table.rows:
        cells: List[str] = []
        for cell in row.cells:
            cell_text = " ".join(cell.text.split())
            if cell_text and (not cells or cells[-1] != cell_text):
                cells.append(cell_text)
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def load_docx(path: Path, filename: str) -> List[Document]:
    """Extract sections from a Word (.docx) file. Metadata stores source and heading/section (never page)."""
    try:
        word_doc = DocxDocument(str(path))
    except Exception as exc:
        raise ValueError(
            f"Could not read Word file '{filename}'. The file may be empty or damaged."
        ) from exc

    docs: List[Document] = []
    current_location = "Section 1"
    buffer: List[str] = []

    def flush_section() -> None:
        text = "\n".join(buffer).strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "location": current_location},
                )
            )
        buffer.clear()

    for block in _iter_docx_blocks(word_doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            if _is_heading(block):
                flush_section()
                current_location = text[:120]
                buffer.append(text)
            else:
                buffer.append(text)
        elif isinstance(block, Table):
            table_text = _table_to_text(block).strip()
            if table_text:
                buffer.append(table_text)

    flush_section()

    if not docs:
        raise ValueError(
            f"No readable text found in Word file '{filename}'. The document appears empty."
        )
    return docs


def split_docs(
    docs: List[Document],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Document]:
    """Split documents into chunks using RecursiveCharacterTextSplitter and assign deterministic IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    counter: Dict[Tuple[str, str], int] = {}
    for chunk in chunks:
        key = (
            str(chunk.metadata.get("source", "doc")),
            str(chunk.metadata.get("location", "section")),
        )
        counter[key] = counter.get(key, 0) + 1
        chunk.id = f"{key[0]}:{key[1]}:c{counter[key]}"
    return chunks


def ingest_file(
    user_id: int,
    path: Path,
    filename: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> Tuple[str, int]:
    """Read, split, and index a PDF or DOCX into a per-user Chroma collection.

    Uploading the same filename again for the same user replaces all old chunks.
    Returns (collection_name, chunk_count).
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Only PDF (.pdf) and Word (.docx) files are allowed."
        )

    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    pages_or_sections = (
        load_pdf(path, filename) if ext == ".pdf" else load_docx(path, filename)
    )
    chunks = split_docs(pages_or_sections, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError(f"Could not extract any text chunks from '{filename}'.")

    col_name = collection_name(user_id, filename)
    delete_collection(col_name)
    store = get_store(col_name)

    for start in range(0, len(chunks), 64):
        batch = chunks[start : start + 64]
        store.add_documents(batch, ids=[c.id for c in batch])

    return col_name, len(chunks)
