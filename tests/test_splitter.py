# 文件：tests/test_splitter.py
"""步骤 2.2 结构感知切分的单元测试。

覆盖：
    1. 按标题分组、标题路径前缀、表格文本进入块；
    2. 同标题路径但不同页不在同一个 chunk；
    3. 长 section 按长度切分并保留 overlap。
"""

from __future__ import annotations

from app.rag.models import (
    BlockKind,
    DocumentBlock,
    DocumentMeta,
    ParsedDocument,
    SourceFormat,
)
from app.rag.splitter import CHUNK_SIZE, split_document


def _meta() -> DocumentMeta:
    """构造测试用文档元数据。

    返回：
        固定 doc_id=doc-1 的 DocumentMeta。
    """

    return DocumentMeta(
        doc_id="doc-1",
        title="员工手册",
        source="handbook.md",
        version="1",
    )


def test_split_groups_by_heading_and_keeps_table() -> None:
    """同一节内的段落与表格合并切分，标题作为前缀，不单独成块。"""

    document = ParsedDocument(
        meta=_meta(),
        source_format=SourceFormat.MARKDOWN,
        blocks=(
            DocumentBlock(
                text="员工手册",
                page=1,
                kind=BlockKind.HEADING,
                heading_path=("员工手册",),
            ),
            DocumentBlock(
                text="年假",
                page=1,
                kind=BlockKind.HEADING,
                heading_path=("员工手册", "年假"),
            ),
            DocumentBlock(
                text="年假按累计工作年限计算。",
                page=1,
                heading_path=("员工手册", "年假"),
            ),
            DocumentBlock(
                text="工作年限 | 年假天数\n1-10 年 | 5 天",
                page=1,
                kind=BlockKind.TABLE,
                heading_path=("员工手册", "年假"),
            ),
            DocumentBlock(
                text="报销",
                page=1,
                kind=BlockKind.HEADING,
                heading_path=("员工手册", "报销"),
            ),
            DocumentBlock(
                text="报销需在费用发生后 30 天内提交。",
                page=1,
                heading_path=("员工手册", "报销"),
            ),
        ),
    )

    chunks = split_document(document)

    assert len(chunks) == 2
    assert chunks[0].heading_path == ("员工手册", "年假")
    assert chunks[0].text.startswith("员工手册 > 年假\n\n")
    assert "年假按累计工作年限计算。" in chunks[0].text
    assert "1-10 年 | 5 天" in chunks[0].text
    assert chunks[1].heading_path == ("员工手册", "报销")
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert len(chunks[0].chunk_hash) == 64


def test_split_does_not_cross_page_boundary() -> None:
    """同一标题路径但页码不同，必须切成两个块。"""

    document = ParsedDocument(
        meta=_meta(),
        source_format=SourceFormat.PDF,
        blocks=(
            DocumentBlock(text="第一页内容。", page=1),
            DocumentBlock(text="第二页内容。", page=2),
        ),
    )

    chunks = split_document(document)

    assert [chunk.page for chunk in chunks] == [1, 2]
    assert chunks[0].text == "第一页内容。"
    assert chunks[1].text == "第二页内容。"


def test_long_section_splits_with_overlap() -> None:
    """超长 section 按长度切分，相邻块保留 overlap。"""

    document = ParsedDocument(
        meta=_meta(),
        source_format=SourceFormat.PDF,
        blocks=(DocumentBlock(text="甲" * 900, page=1),),
    )

    chunks = split_document(document)

    assert len(chunks) >= 2
    assert all(len(chunk.text) <= CHUNK_SIZE for chunk in chunks)
    assert chunks[0].text[-40:] in chunks[1].text
    assert all(len(chunk.chunk_hash) == 64 for chunk in chunks)
