# 文件：app/rag/loader.py
"""文档解析与清洗。

职责：
    把 PDF / Word / Markdown 文件解析成统一的 ParsedDocument：
    保留 PDF 真实页码与 Word / Markdown 的标题层级，把表格转成纯文本，
    去掉 PDF 页眉页脚，并把单文件失败收敛为 ParseError。

边界：
    - 不做切分、向量化、入库（分别属于步骤 2.2 / 2.3）；
    - 不做 OCR：扫描版 PDF 直接抛 ParseError；
    - 不支持旧版 .doc、HTML、PPTX 等格式；
    - 不做权限校验，不修改源文件；
    - 本模块不调用上游模型和 Redis，因此不涉及总纲 5.4 熔断、5.5 租约。

依赖：
    pypdf、python-docx、markdown-it-py；app.rag.models。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Final

from docx import Document as OpenDocx  # open_docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from markdown_it import MarkdownIt
from markdown_it.token import Token
from pypdf import PdfReader

from app.rag.models import (
    BlockKind,
    DocumentBlock,
    DocumentMeta,
    ParsedDocument,
    ParseError,
    ParseFailureReason,
    SourceFormat,
)

# 扩展名 -> 格式。大小写不敏感；新增格式时必须同时补 load_document 的分支。
_SUFFIX_TO_FORMAT: Final[dict[str, SourceFormat]] = {
    ".pdf": SourceFormat.PDF,
    ".docx": SourceFormat.DOCX,
    ".md": SourceFormat.MARKDOWN,
    ".markdown": SourceFormat.MARKDOWN,
}

# 页眉页脚去噪参数。少于 3 页时无法区分“重复页眉”和“正常的短文本”，
# 所以 1–2 页的文档不启用去噪：宁可保留噪声，也不误删正文。
_MIN_PAGES_FOR_RUNNING_LINE_DEDUPE: Final[int] = 3
# 同一行在至少 60% 的页面首尾出现，才认定为页眉 / 页脚；
# 3 页文档允许缺 1 页仍能识别，阈值取 60%。
_RUNNING_LINE_PAGE_RATIO: Final[float] = 0.6
# 每页只检查首尾各 2 个非空行，正文中间的重复语句不处理。
_EDGE_LINE_COUNT: Final[int] = 2
# 纯页码行：第 3 页 / - 3 - / 3 / Page 3 of 10。只对页面首尾区域生效。
_PAGE_NUMBER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?:"
    r"第\s*\d+\s*页(?:\s*共\s*\d+\s*页)?"
    r"|[-–—]?\s*\d+\s*[-–—]?(?:\s*/\s*\d+)?"
    r"|page\s+\d+(?:\s+of\s+\d+)?"
    r")$",
    re.IGNORECASE,
)
# 扫描件判定：去噪后平均每页可提取字符数低于 10，视为没有可用文本。
# 阈值故意取低：宁可把稀疏文本判为扫描件，也不把扫描件静默索引成空文档。
_MIN_PDF_TEXT_CHARS_PER_PAGE: Final[int] = 10
# Word 与 Markdown 的标题级别上限；1–6 以外的不算标题。
_MAX_HEADING_LEVEL: Final[int] = 6
# Word 的 outlineLvl 从 0 开始，转换成标题级别要加 1。
_OUTLINE_LEVEL_OFFSET: Final[int] = 1
# Word 内置标题样式名：Heading 1 / 标题 1（大小写与空格兼容）。
_DOCX_HEADING_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?:heading|标题)\s*(\d+)$",
    re.IGNORECASE,
)


# @dataclass(frozen=True, slots=True)：定义一个不可变的内部结果对象；
# frozen 防止解析器之间互相改结果，slots 减少每个文档实例的内存占用。
# 只在模块内部使用，不暴露给调用方，避免把私有结构固化进公共 API。
@dataclass(frozen=True, slots=True)
class _RawParse:
    """解析器的原始产物：块列表 + 可选的推断标题。

    Attributes:
        blocks: 已按文档顺序排列的块；可以暂时为空（由 load_document 统一判空）。
        title: 解析器从文档结构中找到的标题；找不到时为 None。
    """

    blocks: tuple[DocumentBlock, ...]
    title: str | None = None


def load_document(
    path: str | Path,
    *,
    doc_id: str,
    version: str = "1",
    title: str | None = None,
) -> ParsedDocument:
    """解析一个 PDF / Word / Markdown 文件。

    参数：
        path: 源文件路径；格式由扩展名决定（大小写不敏感），必须是普通文件。
        doc_id: 业务侧稳定的文档 ID，不能为空；用于引用与后续幂等入库。
        version: 文档版本号，不能为空；默认 "1"，调用方有版本号时应显式传入。
        title: 人工指定的标题，优先级最高；不传时使用解析器推断的标题，
            再兜底为文件名（不含扩展名）。

    返回：
        ParsedDocument：blocks 至少有一个，顺序与原文一致；
        每个块带 page、kind 与 heading_path。

    异常：
        ParseError: 文件不存在、扩展名不支持、内容损坏、PDF 加密或扫描件、
            或清洗后没有有效文本时抛出；调用方只需捕获这一种异常。
        ValueError: doc_id 或 version 去掉首尾空白后为空时抛出。

    副作用：
        只读文件系统，不写文件、不写日志、不访问网络；相同输入得到相同输出。
        无共享可变状态，可在 Celery 多进程 worker 中并发调用。
    """

    file_path = Path(path)

    # 先判存在性，把路径错误也收敛进 ParseError，worker 不需要区分 OSError
    if not file_path.is_file():
        raise ParseError(
            ParseFailureReason.FILE_NOT_FOUND,
            source=file_path.name,
            message="文件不存在或不是普通文件",
        )

    # 调用方参数错误不属于“文件解析失败”，单独用 ValueError 暴露
    normalized_doc_id = doc_id.strip()
    normalized_version = version.strip()
    if not normalized_doc_id or not normalized_version:
        raise ValueError("doc_id 与 version 不能为空")

    source_format = _detect_format(file_path)

    try:
        if source_format is SourceFormat.PDF:
            raw = _parse_pdf(file_path)
        elif source_format is SourceFormat.DOCX:
            raw = _parse_docx(file_path)
        elif source_format is SourceFormat.MARKDOWN:
            raw = _parse_markdown(file_path)
        else:
            # 防御未来新增格式却忘了加分支：宁可报错，不要默默按 Markdown 解析
            raise ParseError(
                ParseFailureReason.UNSUPPORTED_FORMAT,
                source=file_path.name,
                message=f"不支持的文件类型：{file_path.suffix or '(无扩展名)'}",
            )
    except ParseError:
        # 已带原因分类的错误原样上抛，保留具体 reason（加密 / 扫描件等）
        raise
    except OSError as exc:
        # 读取阶段的文件系统错误单独归类，避免和“文件内容损坏”混在一起
        raise ParseError(
            ParseFailureReason.UNREADABLE,
            source=file_path.name,
            message="文件无法读取",
        ) from exc
    except Exception as exc:
        # 第三方库的异常类型不稳定（损坏文件可能抛各种错误），统一收敛；
        # from exc 保留原始堆栈，排障时仍能从日志看到根因
        raise ParseError(
            ParseFailureReason.CORRUPTED,
            source=file_path.name,
            message="文档内容无法解析",
        ) from exc

    if not raw.blocks:
        raise ParseError(
            ParseFailureReason.EMPTY,
            source=file_path.name,
            message="文档没有可提取的文本",
        )

    meta = DocumentMeta(
        doc_id=normalized_doc_id,
        title=_pick_title(title, raw.title, file_path.stem),
        source=file_path.name,
        version=normalized_version,
    )
    return ParsedDocument(
        meta=meta,
        source_format=source_format,
        blocks=raw.blocks,
    )


def _detect_format(file_path: Path) -> SourceFormat:
    """按扩展名判断文档格式。

    参数：
        file_path: 源文件路径；只看 suffix，不读内容。

    返回：
        SourceFormat 枚举值。

    异常：
        ParseError: 扩展名不在支持列表时抛出（reason=UNSUPPORTED_FORMAT）。
    """

    suffix = file_path.suffix.lower()
    source_format = _SUFFIX_TO_FORMAT.get(suffix)
    if source_format is None:
        # 空扩展名也报“不支持”，提示里保留原后缀，便于用户知道传错了什么
        shown = suffix if suffix else "(无扩展名)"
        raise ParseError(
            ParseFailureReason.UNSUPPORTED_FORMAT,
            source=file_path.name,
            message=f"不支持的文件类型：{shown}",
        )
    return source_format


def _pick_title(*candidates: str | None) -> str:
    """取第一个非空标题，并统一压成单行。

    参数：
        candidates: 按优先级排列的候选标题；None 与全空白会被跳过。

    返回：
        第一个清洗后非空的标题；全部为空时返回 "untitled"。
    """

    for candidate in candidates:
        if candidate is None:
            continue
        cleaned = _normalize_line(candidate)
        if cleaned:
            return cleaned
    # 调用方总会传文件 stem（非空），这里只是防御极端情况
    return "untitled"


def _normalize_line(text: str) -> str:
    """把任意空白（含换行、全角空格）压成一个空格并去掉首尾空白。

    参数：
        text: 原始文本；允许为空字符串。

    返回：
        单行文本；全空白输入返回空字符串。
    """

    return " ".join(text.split())


def _normalize_text(text: str) -> str:
    """清洗多行块的文本：统一换行、压缩行内空白、删除空行。

    参数：
        text: 原始文本；允许为空字符串。

    返回：
        清洗后的多行文本；全空白输入返回空字符串。
        保留行与行之间的换行，供 Word 段落内的软换行使用。
    """

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_normalize_line(line) for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line)


def _clean_code(text: str) -> str:
    """清洗代码块：只统一换行和去掉行尾空白，保留行首缩进与内部空行。

    参数：
        text: Markdown 代码块内容。

    返回：
        去掉整体首尾空行后的代码文本；空代码块返回空字符串。
    """

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip("\n")


def _parse_pdf(file_path: Path) -> _RawParse:
    """解析 PDF：逐页抽取文本，去页眉页脚，保留真实页码。

    参数：
        file_path: 已确认存在的 .pdf 文件路径。

    返回：
        _RawParse；PDF 没有可靠的标题层级，blocks 的 heading_path 均为空元组，
        page 为 1-based 的真实页码；解析器不判空（由 load_document 负责）。

    异常：
        ParseError: PDF 加密且无法用空密码打开、没有任何页面、或所有页面
            都没有可用文本（扫描件）时抛出；其他解析异常由 load_document
            统一收敛为 CORRUPTED。

    副作用：
        只读文件。
    """

    reader = PdfReader(str(file_path))

    # 加密 PDF 可能允许“空密码”打开（只设置权限密码）；能打开就不打扰用户。
    # 打不开时直接给 ENCRYPTED，而不是让调用方猜是不是文件损坏。
    if reader.is_encrypted:
        try:
            decrypted = bool(reader.decrypt(""))
        except Exception as exc:
            raise ParseError(
                ParseFailureReason.ENCRYPTED,
                source=file_path.name,
                message="PDF 已加密，无法提取文本",
            ) from exc
        if not decrypted:
            raise ParseError(
                ParseFailureReason.ENCRYPTED,
                source=file_path.name,
                message="PDF 已加密，无法提取文本",
            )

    if len(reader.pages) == 0:
        raise ParseError(
            ParseFailureReason.EMPTY,
            source=file_path.name,
            message="PDF 没有任何页面",
        )

    raw_pages: list[list[str]] = []
    for page in reader.pages:
        # extract_text() 可能返回 None 或空串；两者都按“本页无文本”处理
        text = page.extract_text() or ""
        raw_pages.append([_normalize_line(line) for line in text.splitlines()])

    pages = _strip_running_lines(raw_pages)
    print(pages)

    # 去噪后再统计字符：扫描件常带重复页眉页脚，必须在去噪后判断，
    # 否则水印文字会被误当成“有内容”
    total_chars = sum(len(line) for lines in pages for line in lines)
    if total_chars < _MIN_PDF_TEXT_CHARS_PER_PAGE * len(pages):
        raise ParseError(
            ParseFailureReason.SCANNED_PDF,
            source=file_path.name,
            message="PDF 未提取到可读文本，可能为扫描件或空文档；当前版本不支持 OCR",
        )

    blocks: list[DocumentBlock] = []
    for page_number, lines in enumerate(pages, start=1):
        for paragraph in _group_pdf_paragraphs(lines):
            # 每个段落是一个块；page 保留真实页码，供最终引用回溯到原 PDF 页
            blocks.append(
                DocumentBlock(
                    text=paragraph,
                    page=page_number,
                    kind=BlockKind.PARAGRAPH,
                )
            )

    title: str | None = None
    metadata = reader.metadata
    if metadata is not None and metadata.title:
        title = _normalize_line(str(metadata.title)) or None

    return _RawParse(blocks=tuple(blocks), title=title)


def _strip_running_lines(pages: list[list[str]]) -> list[list[str]]:
    """去掉 PDF 页面首尾重复出现的页眉 / 页脚与纯页码行。

    参数：
        pages: 每页一个行列表；行已压成单行，空行用 "" 表示。

    返回：
        新的页面列表；保留原行顺序和空行，只删除命中的首尾行。

    规则：
        - 页数少于 3 时不启用：页数太少，无法区分页眉和正常重复内容；
        - 只在每页首尾各 2 个非空行中找重复，正文中间的重复行不处理；
        - 同一行在至少 60% 页面的首尾出现才删除；
        - 纯页码行只删首尾区域内的，避免误删正文里的数字。

    副作用：
        不修改入参列表，返回新列表。
    """

    page_count = len(pages)
    if page_count < _MIN_PAGES_FOR_RUNNING_LINE_DEDUPE:
        return [list(lines) for lines in pages]

    # 统计每行出现在多少页的首尾区域；用 set 防止同页的重复行重复计数
    edge_line_counts: Counter[str] = Counter()
    for lines in pages:
        for index in _edge_indices(lines):
            line = lines[index]
            if line and not _PAGE_NUMBER_PATTERN.fullmatch(line):
                edge_line_counts[line] += 1

    threshold = ceil(page_count * _RUNNING_LINE_PAGE_RATIO)
    running_lines = {
        line
        for line, count in edge_line_counts.items()
        # len(line) > 1：避免把反复出现的单个字符当成页眉整个删掉
        if count >= threshold and len(line) > 1
    }

    cleaned_pages: list[list[str]] = []
    for lines in pages:
        edges = _edge_indices(lines)
        cleaned: list[str] = []
        for index, line in enumerate(lines):
            if (
                index in edges
                and line
                and (line in running_lines or _PAGE_NUMBER_PATTERN.fullmatch(line))
            ):
                continue
            cleaned.append(line)
        cleaned_pages.append(cleaned)
    return cleaned_pages


def _edge_indices(lines: list[str]) -> set[int]:
    """返回每页首尾各 N 个非空行的下标集合。

    参数：
        lines: 页面行列表，空行用 "" 表示。

    返回：
        下标集合；非空行少于 2N 时可能覆盖全部非空行，无文本时为空集。
    """

    non_empty = [index for index, line in enumerate(lines) if line]
    return set(non_empty[:_EDGE_LINE_COUNT] + non_empty[-_EDGE_LINE_COUNT:])


def _group_pdf_paragraphs(lines: list[str]) -> list[str]:
    """把页内文本行按空行合并成段落。

    参数：
        lines: 去噪后的页内行，空行用 "" 表示。

    返回：
        段落文本列表；没有空行时整页合并成一个段落。

    说明：
        PDF 的折行是排版结果，不是语义换行，所以用空格合并；
        空行才视为段落边界。
    """

    paragraphs: list[str] = []
    buffer: list[str] = []
    for line in lines:
        if line:
            buffer.append(line)
        elif buffer:
            paragraphs.append(" ".join(buffer))
            buffer = []
    if buffer:
        paragraphs.append(" ".join(buffer))
    return paragraphs


def _parse_docx(file_path: Path) -> _RawParse:
    """解析 Word（.docx）：按正文顺序抽取段落与表格，保留标题层级。

    参数：
        file_path: 已确认存在的 .docx 文件路径。

    返回：
        _RawParse；page 固定为 1（python-docx 不读取排版分页），
        heading_path 来自 Heading 1–6 / 标题 1–6 样式或段落大纲级别。

    异常：
        由 load_document 统一处理；本函数不主动抛 ParseError。

    副作用：
        只读文件。
    """

    document: DocxDocument = OpenDocx(str(file_path))

    blocks: list[DocumentBlock] = []
    heading_stack: list[tuple[int, str]] = []
    first_level1_title: str | None = None

    # 不能只遍历 document.paragraphs：那样会跳过表格，也拿不到表格相对段落的顺序。
    # 直接遍历 body 子元素，按原顺序处理段落和表格。
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            text = _normalize_text(paragraph.text)
            if not text:
                continue

            level = _docx_heading_level(paragraph)
            if level is not None:
                # 标题压成单行，避免标题里的软换行进入 heading_path
                heading_text = _normalize_line(text)
                _push_heading(heading_stack, level, heading_text)
                if level == 1 and first_level1_title is None:
                    first_level1_title = heading_text
                blocks.append(
                    DocumentBlock(
                        text=heading_text,
                        page=1,
                        kind=BlockKind.HEADING,
                        heading_path=_heading_path(heading_stack),
                    )
                )
            else:
                blocks.append(
                    DocumentBlock(
                        text=text,
                        page=1,
                        kind=BlockKind.PARAGRAPH,
                        heading_path=_heading_path(heading_stack),
                    )
                )
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            table_text = _docx_table_text(table)
            if table_text:
                blocks.append(
                    DocumentBlock(
                        text=table_text,
                        page=1,
                        kind=BlockKind.TABLE,
                        heading_path=_heading_path(heading_stack),
                    )
                )

    core_title = _normalize_line(document.core_properties.title or "")
    title = first_level1_title or core_title or None
    return _RawParse(blocks=tuple(blocks), title=title)


def _docx_heading_level(paragraph: Paragraph) -> int | None:
    """读取 Word 段落的标题级别（1–6），正文返回 None。

    参数：
        paragraph: python-docx 的段落对象。

    返回：
        1–6 表示 Heading 1–6；正文、列表、Title 等返回 None。

    规则：
        先看样式名（兼容英文 Heading N 与中文 标题N），再看段落大纲级别。
    """

    style = paragraph.style
    style_name = style.name if style is not None else ""
    match = _DOCX_HEADING_PATTERN.match(style_name.strip())
    if match is not None:
        level = int(match.group(1))
        if 1 <= level <= _MAX_HEADING_LEVEL:
            return level

    # 样式被改成自定义名字时，段落大纲级别仍然可用
    paragraph_properties = paragraph._p.pPr
    if paragraph_properties is None:
        return None
    outline = paragraph_properties.find(qn("w:outlineLvl"))
    if outline is None:
        return None
    raw_level = outline.get(qn("w:val"))
    if raw_level is None:
        return None
    try:
        level = int(raw_level) + _OUTLINE_LEVEL_OFFSET
    except ValueError:
        # Word 文件可能被手工改坏，非法值按正文处理，不让整篇文档解析失败
        return None
    return level if 1 <= level <= _MAX_HEADING_LEVEL else None


def _push_heading(stack: list[tuple[int, str]], level: int, text: str) -> None:
    """把新标题压入标题栈，维护从顶层到当前的路径。

    参数：
        stack: 每项为 (level, title) 的栈；按标题出现顺序原地修改。
        level: 标题级别，1–6；数值越小层级越高。
        text: 标题文本，非空（调用方已清洗）。

    返回：
        无。

    副作用：
        原地弹出同级与更深层级的旧标题，再压入新标题；
        因此下一个正文块拿到的路径总是当前章节的完整路径。
    """

    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, text))


def _heading_path(stack: list[tuple[int, str]]) -> tuple[str, ...]:
    """把标题栈转成不可变的路径元组。

    参数：
        stack: 当前的标题栈，元素为 (level, title)。

    返回：
        从顶层到当前的标题元组；没有标题时为空元组。
    """

    return tuple(title for _, title in stack)


def _docx_table_text(table: Table) -> str:
    """把 Word 表格转成每行一条的纯文本（单元格用 " | " 分隔）。

    参数：
        table: python-docx 的 Table 对象。

    返回：
        去掉全空行后的文本；整张表为空时返回空字符串。

    规则：
        合并单元格会按 python-docx 的行为重复出现在多个列位置；
        本步不做表格结构还原，只保证内容不丢。
    """

    rows: list[str] = []
    for row in table.rows:
        cells = [_normalize_line(cell.text) for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _parse_markdown(file_path: Path) -> _RawParse:
    """解析 Markdown：保留 ATX 标题层级，把 GFM 管道表格转成文本。

    参数：
        file_path: 已确认存在的 .md / .markdown 文件路径。

    返回：
        _RawParse；page 固定为 1（Markdown 没有分页概念），
        heading_path 来自 # 标题层级，标题的推断取第一个 H1。

    异常：
        由 load_document 统一处理；非 UTF-8 文件会被上层归类为 CORRUPTED。

    副作用：
        只读文件；每次解析新建解析器实例，避免解析状态跨文件共享。
    """

    text = file_path.read_text(encoding="utf-8-sig")
    # 每次调用新建解析器：不为一个文档保留任何跨文件状态，失败隔离更彻底
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(text)

    blocks: list[DocumentBlock] = []
    heading_stack: list[tuple[int, str]] = []
    first_h1: str | None = None

    index = 0
    while index < len(tokens):
        token = tokens[index]

        if token.type == "heading_open":
            level = int(token.tag[1:])
            inline = _next_inline(tokens, index)
            heading_text = _normalize_line(_inline_plain(inline)) if inline is not None else ""
            if 1 <= level <= _MAX_HEADING_LEVEL and heading_text:
                _push_heading(heading_stack, level, heading_text)
                if level == 1 and first_h1 is None:
                    first_h1 = heading_text
                blocks.append(
                    DocumentBlock(
                        text=heading_text,
                        page=1,
                        kind=BlockKind.HEADING,
                        heading_path=_heading_path(heading_stack),
                    )
                )
            index += 1
            continue

        if token.type == "paragraph_open":
            inline = _next_inline(tokens, index)
            paragraph_text = _normalize_text(_inline_plain(inline)) if inline is not None else ""
            if paragraph_text:
                blocks.append(
                    DocumentBlock(
                        text=paragraph_text,
                        page=1,
                        kind=BlockKind.PARAGRAPH,
                        heading_path=_heading_path(heading_stack),
                    )
                )
            index += 1
            continue

        if token.type in {"fence", "code_block"}:
            code = _clean_code(token.content)
            if code:
                blocks.append(
                    DocumentBlock(
                        text=code,
                        page=1,
                        kind=BlockKind.PARAGRAPH,
                        heading_path=_heading_path(heading_stack),
                    )
                )
            index += 1
            continue

        if token.type == "table_open":
            rows, table_close_index = _markdown_table_rows(tokens, index)
            table_text = "\n".join(" | ".join(row) for row in rows if any(row))
            if table_text:
                blocks.append(
                    DocumentBlock(
                        text=table_text,
                        page=1,
                        kind=BlockKind.TABLE,
                        heading_path=_heading_path(heading_stack),
                    )
                )
            # 直接跳到 table_close 之后，避免单元格里的 inline token 被当成普通段落
            index = table_close_index + 1
            continue

        index += 1

    return _RawParse(blocks=tuple(blocks), title=first_h1)


def _next_inline(tokens: list[Token], open_index: int) -> Token | None:
    """取块级 open token 后面的 inline token。

    参数：
        tokens: 完整 token 列表。
        open_index: paragraph_open / heading_open 所在下标。

    返回：
        紧随其后的 inline token；结构异常时返回 None。
    """

    next_index = open_index + 1
    if next_index >= len(tokens):
        return None
    candidate = tokens[next_index]
    return candidate if candidate.type == "inline" else None


def _inline_plain(token: Token) -> str:
    """把 inline token 的子节点拼成纯文本。

    参数：
        token: markdown-it 的 inline token；children 可能为 None。

    返回：
        去掉强调、链接等标记后的文本；软换行转空格，硬换行保留为换行。

    规则：
        只保留可检索的文字内容（text / code_inline / image 的 alt 文本），
        不生成任何 HTML，避免把标签带进向量库。
    """

    parts: list[str] = []
    for child in token.children or []:
        if child.type in {"text", "code_inline", "image"}:
            parts.append(child.content)
        elif child.type == "softbreak":
            parts.append(" ")
        elif child.type == "hardbreak":
            parts.append("\n")
    return "".join(parts)


def _markdown_table_rows(
    tokens: list[Token],
    table_open_index: int,
) -> tuple[list[list[str]], int]:
    """从 table_open 开始收集表格行，直到 table_close。

    参数：
        tokens: 完整 token 列表。
        table_open_index: table_open token 的下标。

    返回：
        (行列表, table_close 下标)；行的每个元素是单元格文本（已清洗）；
        如果 token 列表异常结束，返回已收集到的行和最后一个下标。
    """

    rows: list[list[str]] = []
    current_row: list[str] = []
    index = table_open_index + 1
    while index < len(tokens):
        token = tokens[index]
        if token.type == "table_close":
            return rows, index
        if token.type == "tr_open":
            current_row = []
        elif token.type == "tr_close":
            if any(current_row):
                rows.append(current_row)
        elif token.type == "inline":
            current_row.append(_normalize_line(_inline_plain(token)))
        index += 1
    return rows, index - 1


if __name__ == "__main__":
    path = "/home/ddk/ai-agent-backend/agent_test1_project/tests/fixtures/rag/sample.pdf"
    document = load_document(path, doc_id="pdf-001", title="ACME 员工手册")
