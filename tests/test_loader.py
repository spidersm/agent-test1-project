# 文件：tests/test_loader.py
"""步骤 2.1 文档解析与清洗的单元测试。

覆盖：
    1. Markdown / Word / PDF 三类样本都能解析出带页码的块；
    2. 标题层级、表格转文本、PDF 页眉页脚去噪；
    3. 损坏、扫描件、格式不支持、文件缺失、空文档都只抛 ParseError；
    4. 单个文件失败不影响后续文件解析（单文件失败隔离）。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter

from app.rag.loader import load_document
from app.rag.models import (
    BlockKind,
    ParsedDocument,
    ParseError,
    ParseFailureReason,
    SourceFormat,
)

# 样本目录：与测试文件同级；先运行 build_samples.py 生成三份样本。
_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "rag"
_SAMPLE_MD = _FIXTURE_DIR / "sample.md"
_SAMPLE_DOCX = _FIXTURE_DIR / "sample.docx"
_SAMPLE_PDF = _FIXTURE_DIR / "sample.pdf"

# 空白页尺寸用 A4（单位 point），只为让扫描件样本结构完整。
_A4_WIDTH_PT = 595
_A4_HEIGHT_PT = 842


def _write_blank_pdf(path: Path) -> None:
    """写一个只有空白页的 PDF，模拟没有文字层的扫描件。

    参数：
        path: 目标文件路径。

    返回：
        无。

    副作用：
        覆盖写入 path。
    """

    writer = PdfWriter()
    writer.add_blank_page(width=_A4_WIDTH_PT, height=_A4_HEIGHT_PT)
    with path.open("wb") as file:
        writer.write(file)


def test_markdown_parses_headings_and_tables() -> None:
    """Markdown 样本：标题路径、表格转文本、页码字段都正确。"""

    document: ParsedDocument = load_document(_SAMPLE_MD, doc_id="md-001")

    assert document.source_format is SourceFormat.MARKDOWN
    assert document.meta.doc_id == "md-001"
    assert document.meta.title == "员工手册"
    assert document.meta.source == "sample.md"
    assert document.meta.version == "1"
    assert all(block.page == 1 for block in document.blocks)

    headings = [block.text for block in document.blocks if block.kind is BlockKind.HEADING]
    assert headings == ["员工手册", "年假", "报销"]

    tables = [block for block in document.blocks if block.kind is BlockKind.TABLE]
    assert len(tables) == 1
    assert tables[0].heading_path == ("员工手册", "年假")
    assert "1-10 年 | 5 天" in tables[0].text


def test_markdown_code_fence_is_not_heading(tmp_path: Path) -> None:
    """代码块里的 # 不能被当成标题。"""

    source = tmp_path / "snippet.md"
    source.write_text(
        "# 文档\n\n```text\n# 不是标题\n密码不得外传\n```\n\n正文\n",
        encoding="utf-8",
    )
    document = load_document(source, doc_id="md-code")

    headings = [block.text for block in document.blocks if block.kind is BlockKind.HEADING]
    assert headings == ["文档"]

    code_blocks = [block for block in document.blocks if "# 不是标题" in block.text]
    assert len(code_blocks) == 1
    assert code_blocks[0].kind is BlockKind.PARAGRAPH
    assert code_blocks[0].heading_path == ("文档",)
    assert any(block.text == "正文" for block in document.blocks)


def test_docx_keeps_order_and_table() -> None:
    """Word 样本：标题层级、表格位置、正文顺序都保留。"""

    document = load_document(_SAMPLE_DOCX, doc_id="docx-001")
    assert document.source_format is SourceFormat.DOCX
    assert document.meta.title == "员工手册"
    assert all(block.page == 1 for block in document.blocks)

    headings = [block.text for block in document.blocks if block.kind is BlockKind.HEADING]
    assert headings == ["员工手册", "请假制度", "报销制度"]

    table_index = next(
        index for index, block in enumerate(document.blocks) if block.kind is BlockKind.TABLE
    )
    table = document.blocks[table_index]
    assert table.heading_path == ("员工手册", "请假制度")
    assert "年假天数" in table.text
    assert " | " in table.text

    # 表格在“报销制度”之前，证明遍历的是正文顺序而不是先段落后表格
    reimbursement_index = next(
        index for index, block in enumerate(document.blocks) if block.text == "报销制度"
    )
    assert table_index < reimbursement_index


def test_pdf_parses_pages_and_strips_running_lines() -> None:
    """PDF 样本：页码真实、页眉页脚被去掉。"""

    document = load_document(_SAMPLE_PDF, doc_id="pdf-001", title="ACME 员工手册")
    assert document.source_format is SourceFormat.PDF
    assert document.meta.title == "ACME 员工手册"
    assert {block.page for block in document.blocks} == {1, 2, 3}

    full_text = "\n".join(block.text for block in document.blocks)
    assert "ACME Internal Knowledge Base" not in full_text
    assert "Page 1 of 3" not in full_text
    assert "Page 2 of 3" not in full_text
    assert "Page 3 of 3" not in full_text

    page_one = "\n".join(block.text for block in document.blocks if block.page == 1)
    assert "Annual leave starts at 5 days." in page_one


def test_scanned_pdf_raises_parse_error(tmp_path: Path) -> None:
    """没有文字层的 PDF 必须以 SCANNED_PDF 失败，不能静默返回空文档。"""

    path = tmp_path / "scanned.pdf"
    _write_blank_pdf(path)

    with pytest.raises(ParseError) as exc_info:
        load_document(path, doc_id="pdf-scan")

    assert exc_info.value.reason is ParseFailureReason.SCANNED_PDF
    assert exc_info.value.source == "scanned.pdf"


def test_corrupt_pdf_raises_parse_error(tmp_path: Path) -> None:
    """损坏文件只抛 ParseError，worker 不会看到解析库的内部异常。"""

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nthis is not a valid pdf\n")

    with pytest.raises(ParseError) as exc_info:
        load_document(path, doc_id="pdf-broken")

    assert exc_info.value.reason is ParseFailureReason.CORRUPTED


def test_unsupported_suffix_raises_parse_error(tmp_path: Path) -> None:
    """未支持的扩展名在读取内容之前就失败。"""

    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(ParseError) as exc_info:
        load_document(path, doc_id="txt-001")

    assert exc_info.value.reason is ParseFailureReason.UNSUPPORTED_FORMAT


def test_missing_file_raises_parse_error(tmp_path: Path) -> None:
    """路径不存在时也归一为 ParseError。"""

    with pytest.raises(ParseError) as exc_info:
        load_document(tmp_path / "missing.pdf", doc_id="pdf-missing")

    assert exc_info.value.reason is ParseFailureReason.FILE_NOT_FOUND


def test_empty_markdown_raises_parse_error(tmp_path: Path) -> None:
    """清洗后没有任何文本时必须以 EMPTY 失败。"""

    path = tmp_path / "empty.md"
    path.write_text("   \n\n\t\n", encoding="utf-8")

    with pytest.raises(ParseError) as exc_info:
        load_document(path, doc_id="md-empty")

    assert exc_info.value.reason is ParseFailureReason.EMPTY


def test_bad_file_does_not_break_next_document(tmp_path: Path) -> None:
    """当前文件失败后，后续文件仍能正常解析。"""

    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nbroken\n")

    with pytest.raises(ParseError):
        load_document(broken, doc_id="pdf-broken")

    document = load_document(_SAMPLE_MD, doc_id="md-after-failure")
    assert document.blocks


def test_blank_doc_id_is_rejected() -> None:
    """调用方参数错误用 ValueError，与文件解析失败区分开。"""

    with pytest.raises(ValueError):
        load_document(_SAMPLE_MD, doc_id="   ")
