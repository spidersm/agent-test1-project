# 文件：tests/fixtures/rag/build_samples.py
"""生成 2.1 的三份测试样本。

职责：
    生成 sample.md、sample.docx、sample.pdf 三个文件，供 tests/test_loader.py 使用；
    同时展示每种格式里需要被正确解析的结构（标题、表格、页眉页脚）。

边界：
    只用于测试，不参与线上运行；不访问网络、不依赖真实业务数据。
    生成的 PDF 只含 ASCII 文本，避免在样本里引入字体嵌入问题。

依赖：
    python-docx（写 Word）；标准库（写 Markdown 与最小 PDF）。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from docx import Document

# Markdown 样本：一级标题作为文档标题，二级标题下挂段落与管道表格。
_MARKDOWN_SAMPLE: Final[str] = """# 员工手册

## 年假

员工累计工作满 1 年可享受年假。

| 工作年限 | 年假天数 |
| --- | --- |
| 1-10 年 | 5 天 |
| 10 年以上 | 10 天 |

## 报销

报销需在费用发生后 30 天内提交。
"""

# PDF 样本：三页；每页都有重复页眉与形如 "Page N of 3" 的页码行，
# 正好用来验证页眉页脚去噪。正文必须是 ASCII（见模块头“边界”）。
_PDF_SAMPLE_PAGES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "ACME Internal Knowledge Base",
        "Employee Handbook",
        "Annual leave starts at 5 days.",
        "Page 1 of 3",
    ),
    (
        "ACME Internal Knowledge Base",
        "Expense Policy",
        "Submit receipts within 30 days.",
        "Page 2 of 3",
    ),
    (
        "ACME Internal Knowledge Base",
        "Security Policy",
        "Do not share passwords.",
        "Page 3 of 3",
    ),
)

# PDF 坐标单位是 point；这些常量只服务于样本生成，取值来自 Letter 页面 (612x792)。
_PDF_FONT_SIZE_PT: Final[int] = 12
_PDF_LINE_STEP_PT: Final[int] = 20
_PDF_LEFT_MARGIN_PT: Final[int] = 72
_PDF_TOP_MARGIN_PT: Final[int] = 740
_PDF_PAGE_WIDTH_PT: Final[int] = 612
_PDF_PAGE_HEIGHT_PT: Final[int] = 792


def build_markdown(output_path: Path) -> None:
    """写出 Markdown 样本。

    参数：
        output_path: 目标文件路径；目录必须已存在。

    返回：
        无。

    异常：
        OSError: 目录不存在或无写权限时由 Path.write_text 抛出。

    副作用：
        覆盖写入 output_path，UTF-8 编码。
    """

    output_path.write_text(_MARKDOWN_SAMPLE, encoding="utf-8")


def build_docx(output_path: Path) -> None:
    """写出带标题、段落、表格的 Word 样本。

    参数：
        output_path: 目标文件路径；目录必须已存在。

    返回：
        无。

    异常：
        OSError: 目录不存在或无写权限时由 python-docx 抛出。

    副作用：
        覆盖写入 output_path。
    """

    document = Document()
    document.add_heading("员工手册", level=1)
    document.add_heading("请假制度", level=2)
    document.add_paragraph("年假按累计工作年限计算。")

    table = document.add_table(rows=3, cols=2)
    rows = (
        ("工作年限", "年假天数"),
        ("1-10 年", "5 天"),
        ("10 年以上", "10 天"),
    )
    for row_index, (left, right) in enumerate(rows):
        table.cell(row_index, 0).text = left
        table.cell(row_index, 1).text = right

    document.add_heading("报销制度", level=2)
    document.add_paragraph("报销需在费用发生后 30 天内提交。")
    document.save(str(output_path))


def build_pdf(output_path: Path) -> None:
    """写出三页最小 PDF 样本。

    参数：
        output_path: 目标文件路径；目录必须已存在。

    返回：
        无。

    异常：
        OSError: 目录不存在或无写权限时由 Path.write_bytes 抛出。

    副作用：
        覆盖写入 output_path。
    """

    output_path.write_bytes(_build_pdf_bytes(_PDF_SAMPLE_PAGES))


def _build_pdf_bytes(pages: Sequence[Sequence[str]]) -> bytes:
    """把若干页纯文本组装成最小可用的 PDF 字节串。

    参数：
        pages: 每页若干行文本，必须能用 ASCII 编码；不接受空页列表。

    返回：
        完整的 PDF 字节串（含 xref 与 trailer）。

    异常：
        ValueError: pages 为空时抛出，避免生成无效样本。

    副作用：
        无，纯内存计算。
    """

    if not pages:
        raise ValueError("pages 至少需要一页")

    page_object_numbers = [4 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{number} 0 R" for number in page_object_numbers)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    for index, lines in enumerate(pages):
        content = _pdf_page_content(lines)
        page_number = page_object_numbers[index]
        content_number = page_number + 1
        page_object = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox "
            f"[0 0 {_PDF_PAGE_WIDTH_PT} {_PDF_PAGE_HEIGHT_PT}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_number} 0 R >>"
        )
        objects.append(page_object.encode("ascii"))
        objects.append(
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream"
        )

    return _assemble_pdf(objects)


def _pdf_page_content(lines: Sequence[str]) -> bytes:
    """生成一页的 PDF 内容流。

    参数：
        lines: 页内文本行，均为 ASCII；空行会被当成一行空文本写入。

    返回：
        内容流字节串：每行文本向下移动固定行距。

    异常：
        UnicodeEncodeError: 含非 ASCII 字符时抛出（样本不做字体嵌入）。

    副作用：
        无。
    """

    commands: list[str] = [
        "BT",
        f"/F1 {_PDF_FONT_SIZE_PT} Tf",
        f"{_PDF_LEFT_MARGIN_PT} {_PDF_TOP_MARGIN_PT} Td",
    ]
    for line_index, line in enumerate(lines):
        if line_index > 0:
            commands.append(f"0 -{_PDF_LINE_STEP_PT} Td")
        commands.append(f"({_escape_pdf_text(line)}) Tj")
    commands.append("ET")
    return "\n".join(commands).encode("ascii")


def _escape_pdf_text(text: str) -> str:
    """转义 PDF 字符串字面量中的反斜杠和圆括号。

    参数：
        text: 原始 ASCII 文本。

    返回：
        可安全放入 (...) 中的文本。

    副作用：
        无。
    """

    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _assemble_pdf(objects: list[bytes]) -> bytes:
    """把对象体按 PDF 语法组装，计算每个对象的偏移并写 xref。

    参数：
        objects: 按对象号 1..N 排列的对象体（不含 obj/endobj 包裹）。

    返回：
        完整 PDF 字节串。

    副作用：
        无，纯内存计算。
    """

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{object_number} 0 obj\n".encode("ascii")
        output += body
        output += b"\nendobj\n"

    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("ascii")
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    return bytes(output)


def main() -> None:
    """生成全部样本文件到本脚本所在目录。

    参数：
        无。

    返回：
        无。

    副作用：
        覆盖写入 sample.md、sample.docx、sample.pdf。
    """

    fixture_dir = Path(__file__).resolve().parent
    build_markdown(fixture_dir / "sample.md")
    build_docx(fixture_dir / "sample.docx")
    build_pdf(fixture_dir / "sample.pdf")
    print(f"样本已生成：{fixture_dir}")


if __name__ == "__main__":
    main()
