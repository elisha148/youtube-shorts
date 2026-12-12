"""Write transcripts as Word documents set in Sree Krushnadevaraya.

A .txt file cannot carry a font, so the collected transcripts are also produced as
.docx. Telugu is a complex script in Word: the font must be set on the complex-script
slot (w:cs) and the size on w:szCs, or Word falls back to its default Telugu font.
"""

from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

FONT = "Sree Krushnadevaraya"
SIZE_PT = 14


def _set_font(style) -> None:
    style.font.name = FONT
    style.font.size = Pt(SIZE_PT)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), FONT)
    szcs = rpr.find(qn("w:szCs"))
    if szcs is None:
        szcs = OxmlElement("w:szCs")
        rpr.append(szcs)
    szcs.set(qn("w:val"), str(SIZE_PT * 2))


def _document() -> Document:
    doc = Document()
    for name in ("Normal", "Heading 1", "Heading 2"):
        _set_font(doc.styles[name])
    doc.styles["Heading 1"].font.size = Pt(SIZE_PT + 6)
    doc.styles["Heading 2"].font.size = Pt(SIZE_PT + 2)
    return doc


def _add_transcript(doc: Document, heading: str, url: str, text: str) -> None:
    doc.add_heading(heading, level=1)
    if url:
        doc.add_paragraph(url)
    for line in text.splitlines():
        doc.add_paragraph(line)


def write_single(path: Path, heading: str, url: str, text: str) -> None:
    doc = _document()
    _add_transcript(doc, heading, url, text)
    doc.save(str(path))


def write_combined(path: Path, items) -> None:
    """items: iterable of (heading, url, text)."""
    doc = _document()
    for i, (heading, url, text) in enumerate(items):
        if i:
            doc.add_page_break()
        _add_transcript(doc, heading, url, text)
    doc.save(str(path))
