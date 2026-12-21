# 文件：app/rag/models.py
"""RAG 文档解析的数据模型与解析异常。

职责：
    定义解析结果的统一结构（DocumentMeta / DocumentBlock / ParsedDocument），
    以及格式、块类型、解析失败原因三个枚举。

边界：
    不读写文件、不依赖解析库；只做数据约束与错误语义定义。

依赖：
    pydantic v2；标准库 enum。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class SourceFormat(StrEnum):
    """源文件格式。值用于日志与元数据，分支判断一律用枚举成员。"""

    PDF = "pdf"
    DOCX = "docx"
    MARKDOWN = "markdown"


class BlockKind(StrEnum):
    """解析后的块类型，决定后续切分时如何处理该块。"""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"


class ParseFailureReason(StrEnum):
    """单文件解析失败的原因分类。

    注意：这是内部原因分类，不是对外错误码。对外的错误码继续使用总纲 5.2
    的 INVALID_ARGUMENT；需要 HTTP 响应时，由 API 层把 ParseError 映射为
    400 INVALID_ARGUMENT，不新增错误码。
    """

    FILE_NOT_FOUND = "file_not_found"  # 路径/对象不存在-上传中断、临时文件被清
    UNSUPPORTED_FORMAT = "unsupported_format"  # 扩展名不在白名单-.exe
    UNREADABLE = "unreadable"  # 能打开但读不出来-权限、IO 错误
    CORRUPTED = "corrupted"  # 文件结构损坏-PDF 尾部缺失、docx 解压失败
    ENCRYPTED = "encrypted"  # 有密码保护-加密 PDF
    SCANNED_PDF = "scanned_pdf"  # 纯图片扫描件，无文本层-需要 OCR 才能提取
    EMPTY = "empty"  # 	解析成功但零内容-空白文档、只有图片的 docx


class ParseError(Exception):
    """单个文档解析失败。

    设计说明：
        - 只捕获这一种异常，worker 就能做到单文件失败隔离；
        - 不继承 AppError：解析发生在后台任务里，不在 HTTP 请求路径上；
          对外暴露时由 API 层映射为 400 INVALID_ARGUMENT，不新增错误码。

    Attributes:
        reason: 失败原因分类，供调用方记录与决策。
        source: 文件名（不含目录），避免把服务器绝对路径带进日志或响应。
    """

    def __init__(
        self,
        reason: ParseFailureReason,
        *,
        source: str,
        message: str,
    ) -> None:
        """构造解析异常。

        参数：
            reason: 失败原因分类，必须是 ParseFailureReason 的成员。
            source: 文件名；调用方传 path.name。
            message: 面向日志的说明，不能包含文档正文或密钥。

        返回：
            无（构造函数）。

        副作用：
            无。
        """

        super().__init__(message)
        self.reason = reason
        self.source = source


class DocumentMeta(BaseModel):
    """文档级元数据。

    Attributes:
        doc_id: 业务侧稳定 ID，跨版本不变，用于引用与幂等入库。
        title: 展示标题，非空。
        source: 原始文件名（不含目录）。
        version: 文档版本号，用于区分同一 doc_id 的不同版本。
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1, description="业务侧稳定文档 ID")
    title: str = Field(min_length=1, description="展示标题")
    source: str = Field(min_length=1, description="原始文件名（不含目录）")
    version: str = Field(min_length=1, description="文档版本号")


class DocumentBlock(BaseModel):
    """解析后的最小引用单元。

    Attributes:
        text: 清洗后的文本，不能为空。
        page: 1-based 页码；PDF 为真实页码，DOCX / Markdown 固定为 1。
        kind: 块类型，供切分与引用策略使用。
        heading_path: 从顶层标题到当前块的标题路径；标题块包含它自己。
            没有标题时为空的元组。
    """

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    page: int = Field(ge=1)
    kind: BlockKind = BlockKind.PARAGRAPH
    heading_path: tuple[str, ...] = ()


class ParsedDocument(BaseModel):
    """一个文件的完整解析结果。

    Attributes:
        meta: 文档级元数据。
        source_format: 源格式；不同格式的 page 与 heading_path 可信度不同。
        blocks: 按原文档顺序排列的块，至少一个。
    """

    model_config = ConfigDict(frozen=True)

    meta: DocumentMeta
    source_format: SourceFormat
    blocks: tuple[DocumentBlock, ...] = Field(min_length=1)
