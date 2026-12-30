# 文件：evals/run_eval.py
"""阶段 2 · 项目 B：企业知识库问答的 30 题端到端评测脚本。

职责：
    在内存 Qdrant 上走完整链路（解析→切分→本地编码→入库→召回→重排→引用式回答），
    对 evals/datasets/rag_v1.jsonl 的 30 题逐题评测并计算：检索 Hit@5、引用覆盖率、
    无答案题拒答率，按“检索错 / 切分错 / 生成错”对失败归因；
    生成 docs/eval-report-v1.md 报告与 evals/reports/eval_v1.json 基线，供下一版对比。

边界：
    不经过 HTTP 与 Celery（接口级验收见讲义 5.4 的联调脚本）；不做 LLM-as-Judge
    忠实度评分（6.1 负责）；不修改评测集与语料；不写持久化 Qdrant。

依赖：
    qdrant-client、pydantic；app.core.config / errors；app.llm.client / keyring；
    app.rag.answer / embedder / indexer / loader / reranker / retriever；
    2.4 的 evals.run_retrieval_eval.EvalQuestion（复用数据集模型）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose
from app.rag.answer import AnswerResult, RagAnswerer
from app.rag.embedder import FastEmbedder
from app.rag.indexer import PUBLIC_OWNER_ID, Indexer
from app.rag.loader import load_document
from app.rag.reranker import FastReranker
from app.rag.retriever import LLMQueryRewriter, RetrievalResult, Retriever

# 项目 B 验收线：Hit@5 >= 85%、引用覆盖率 100%、无答案题拒答率 100%。
TARGET_HIT_AT_5: Final[float] = 0.85
TARGET_CITATION_COVERAGE: Final[float] = 1.0
TARGET_NO_ANSWER_REFUSAL: Final[float] = 1.0
# 评测集固定 30 题，数量变化必须显式改代码，避免漏题还显示通过。
EXPECTED_QUESTION_COUNT: Final[int] = 30
# 内存 Qdrant 集合名：与线上 rag_chunks、2.4 评测的 rag_eval 都隔离。
_EVAL_COLLECTION_NAME: Final[str] = "rag_eval_e2e"
# 失败归因三类（总纲项目 B 验收要求）。
ATTRIBUTION_RETRIEVAL: Final[str] = "检索错"
ATTRIBUTION_CHUNKING: Final[str] = "切分错"
ATTRIBUTION_GENERATION: Final[str] = "生成错"
_DEFAULT_REPORT: Final[Path] = Path("docs/eval-report-v1.md")
_DEFAULT_JSON: Final[Path] = Path("evals/reports/eval_v1.json")
# 报告“与上一版对比”展示的指标：(summary 键, 中文名, 格式)
_COMPARE_ROWS: Final[tuple[tuple[str, str, str], ...]] = (
    ("retrieval_hit_at_5", "检索 Hit@5", "pct"),
    ("citation_coverage", "引用覆盖率", "pct"),
    ("no_answer_refusal_rate", "无答案题拒答率", "pct"),
    ("answer_rate", "回答成功率（可回答题，诊断项）", "pct"),
    ("avg_latency_ms", "平均耗时", "ms"),
)


@dataclass(frozen=True, slots=True)
class QuestionOutcome:
    """一道题的端到端评测结果。

    Attributes:
        question_id: 题目编号。
        qtype: 题型：fact / compare / multi_hop / unanswerable。
        question: 题目文本。
        retrieval_hit: 期望文档是否进入检索最终 Top-5；无答案题为 None。
        keyword_in_context: Top-5 片段文本是否含至少一个期望关键词；无答案题为 None。
        answered: 可回答题是否返回了通过引用校验的回答；无答案题为 None。
        refused: 是否以拒答结束。
        coverage: 逐句引用覆盖率（0–1）。
        failure: 未通过原因（AnswerFailure 的值）；通过为 None。
        keyword_in_answer: 返回的回答文本是否含至少一个期望关键词；无答案题为 None。
        attribution: 失败归因：检索错 / 切分错 / 生成错；通过为 None。
        detail: 归因说明（通过时为空串）。
        latency_ms: 检索 + 回答总耗时（毫秒）。
    """

    question_id: str
    qtype: str
    question: str
    retrieval_hit: bool | None
    keyword_in_context: bool | None
    answered: bool | None
    refused: bool
    coverage: float
    failure: str | None
    keyword_in_answer: bool | None
    attribution: str | None
    detail: str
    latency_ms: int


def _read_dataset(path: Path) -> list[Any]:
    """读取并校验评测集 jsonl。

    参数：
        path: 评测集路径；每行一个 JSON 对象。

    返回：
        EvalQuestion 列表；数量必须等于 EXPECTED_QUESTION_COUNT 且 id 不重复。

    异常：
        SystemExit: 某行格式非法、题数不对或 id 重复时抛出。

    副作用：
        复用 2.4 的 EvalQuestion，保证两份评测脚本对 rag_v1.jsonl 的字段口径一致。
    """

    # 延迟导入：只在真正读取数据集时才加载 2.4 的评测脚本，避免模块级副作用
    from evals.run_retrieval_eval import EvalQuestion

    questions: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                questions.append(EvalQuestion.model_validate_json(stripped))
            except ValidationError as exc:
                raise SystemExit(f"{path}:{line_number} 格式不合法：{exc}") from exc
    if len(questions) != EXPECTED_QUESTION_COUNT:
        raise SystemExit(f"评测集应为 {EXPECTED_QUESTION_COUNT} 题，实际 {len(questions)} 题")
    ids = [item.id for item in questions]
    if len(set(ids)) != len(ids):
        raise SystemExit("评测集存在重复的 id")
    return questions


def _evaluate_answerable(
    question: Any, retrieval: RetrievalResult, answer: AnswerResult, latency_ms: int
) -> QuestionOutcome:
    """评估一道可回答题，并在未通过时按三段链路归因。

    参数：
        question: EvalQuestion（fact / compare / multi_hop）。
        retrieval: 同一问题的一次检索结果（算 Hit@5 与关键词位置）。
        answer: RagAnswerer.answer 的返回值。
        latency_ms: 检索 + 回答总耗时（毫秒）。

    返回：
        QuestionOutcome；通过时 attribution 为 None、detail 为空串。

    规则：
        未通过时：期望文档不在 Top-5 → 检索错；Top-5 不含期望关键词 → 切分错；
        否则 → 生成错（上下文已有答案线索，但模型拒答或引用校验未过）。
    """

    expected_docs = set(question.expected_doc_ids)
    retrieved_docs = {chunk.doc_id for chunk in retrieval.chunks}
    retrieval_hit = bool(expected_docs & retrieved_docs)
    keywords = list(question.expected_keywords)
    context_text = "\n".join(chunk.text for chunk in retrieval.chunks)
    keyword_in_context = any(word in context_text for word in keywords) if keywords else False
    answered = answer.failure is None and not answer.refused and bool(answer.citations)
    keyword_in_answer = any(word in answer.answer for word in keywords) if keywords else False
    failure = answer.failure.value if answer.failure is not None else None

    attribution: str | None = None
    detail = ""
    if not answered:
        if not retrieval_hit:
            attribution = ATTRIBUTION_RETRIEVAL
            detail = f"期望文档未进入 Top-5：{sorted(expected_docs)}"
        elif not keyword_in_context:
            attribution = ATTRIBUTION_CHUNKING
            detail = "Top-5 片段不含任何期望关键词，疑似切分或排序丢失答案片段"
        else:
            attribution = ATTRIBUTION_GENERATION
            detail = f"上下文含期望关键词但回答未通过引用校验：failure={failure}"
    return QuestionOutcome(
        question_id=question.id,
        qtype=question.type,
        question=question.question,
        retrieval_hit=retrieval_hit,
        keyword_in_context=keyword_in_context,
        answered=answered,
        refused=answer.refused,
        coverage=answer.coverage,
        failure=failure,
        keyword_in_answer=keyword_in_answer,
        attribution=attribution,
        detail=detail,
        latency_ms=latency_ms,
    )


def _evaluate_unanswerable(question: Any, answer: AnswerResult, latency_ms: int) -> QuestionOutcome:
    """评估一道无答案题：正确拒答即通过，未拒答归为“生成错”。

    参数：
        question: EvalQuestion（type=unanswerable）。
        answer: RagAnswerer.answer 的返回值。
        latency_ms: 检索 + 回答总耗时（毫秒）。

    返回：
        QuestionOutcome；拒答时 attribution 为 None。
    """

    refused = answer.refused
    failure = answer.failure.value if answer.failure is not None else None
    return QuestionOutcome(
        question_id=question.id,
        qtype=question.type,
        question=question.question,
        retrieval_hit=None,
        keyword_in_context=None,
        answered=None,
        refused=refused,
        coverage=answer.coverage,
        failure=failure,
        keyword_in_answer=None,
        attribution=None if refused else ATTRIBUTION_GENERATION,
        detail="" if refused else f"应拒答但返回了回答：failure={failure}",
        latency_ms=latency_ms,
    )


def _rate(numerator: int, denominator: int) -> float:
    """安全计算比例；分母为 0 时返回 0.0。"""

    return numerator / denominator if denominator else 0.0


def _p95(values: Sequence[int]) -> float:
    """用最近秩法取 95 分位；空列表返回 0.0。"""

    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[index])


def _summarize(outcomes: Sequence[QuestionOutcome]) -> dict[str, Any]:
    """聚合全部题目的验收指标与失败归因计数。

    参数：
        outcomes: 逐题结果。

    返回：
        可直接写入 JSON 报告与渲染 markdown 的摘要字典。

    口径：
        引用覆盖率 = 非拒答回答中通过引用校验的比例（失败关闭保证其为 100% 或 0/0）；
        回答成功率 = 通过引用校验的可回答题数 / 可回答题数（诊断项）。
    """

    answerable = [item for item in outcomes if item.qtype != "unanswerable"]
    unanswerable = [item for item in outcomes if item.qtype == "unanswerable"]
    answered = [item for item in answerable if item.answered]
    returned = [item for item in answerable if not item.refused]
    by_type: dict[str, int] = {}
    attribution_counts = {
        ATTRIBUTION_RETRIEVAL: 0,
        ATTRIBUTION_CHUNKING: 0,
        ATTRIBUTION_GENERATION: 0,
    }
    for item in outcomes:
        by_type[item.qtype] = by_type.get(item.qtype, 0) + 1
        if item.attribution is not None:
            attribution_counts[item.attribution] += 1
    latencies = [item.latency_ms for item in outcomes]
    hit_count = sum(1 for item in answerable if item.retrieval_hit)
    refused_count = sum(1 for item in unanswerable if item.refused)
    keyword_count = sum(1 for item in answered if item.keyword_in_answer)
    return {
        "total": len(outcomes),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "by_type": by_type,
        "retrieval_hit_count": hit_count,
        "retrieval_hit_at_5": _rate(hit_count, len(answerable)),
        "answered": len(answered),
        "returned": len(returned),
        "answer_rate": _rate(len(answered), len(answerable)),
        "citation_coverage": _rate(
            sum(1 for item in returned if item.answered is True), len(returned)
        ),
        "no_answer_refused": refused_count,
        "no_answer_refusal_rate": _rate(refused_count, len(unanswerable)),
        "keyword_in_answer_count": keyword_count,
        "keyword_in_answer_rate": _rate(keyword_count, len(answered)),
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
        "p95_latency_ms": _p95(latencies),
        "attribution_counts": attribution_counts,
    }


def _gate_results(summary: dict[str, Any]) -> dict[str, bool]:
    """按项目 B 验收线计算三项门禁是否通过。

    参数：
        summary: _summarize 的返回值。

    返回：
        {"hit_at_5": bool, "citation_coverage": bool, "no_answer_refusal": bool}。

    规则：
        引用覆盖率还要求至少返回过 1 条回答，避免“全部拒答”被算成 100%。
    """

    return {
        "hit_at_5": summary["retrieval_hit_at_5"] >= TARGET_HIT_AT_5,
        "citation_coverage": (
            summary["citation_coverage"] >= TARGET_CITATION_COVERAGE and summary["answered"] > 0
        ),
        "no_answer_refusal": summary["no_answer_refusal_rate"] >= TARGET_NO_ANSWER_REFUSAL,
    }


def _gate_text(flag: bool) -> str:
    """把门禁布尔值转成中文判定。"""

    return "通过" if flag else "未通过"


def _format_metric(value: float, kind: str) -> str:
    """按指标类型格式化数值用于对比表。"""

    if kind == "pct":
        return f"{value:.1%}"
    return f"{value:.0f} ms"


def _ratio_text(numerator: int, denominator: int) -> str:
    """把比例格式化成 “96.2%（25/26）”。"""

    return f"{_rate(numerator, denominator):.1%}（{numerator}/{denominator}）"


def _render_compare(previous: dict[str, Any] | None, summary: dict[str, Any]) -> list[str]:
    """渲染“与上一版对比”章节的 markdown 行。

    参数：
        previous: 上一版报告的 summary；None 表示首版基线。
        summary: 本版 summary。

    返回：
        markdown 行列表。
    """

    if previous is None:
        return [
            "## 4. 与上一版对比",
            "",
            "本版为首个基线（v1）。下一版改动后带 `--compare evals/reports/eval_v1.json` 重跑，",
            "本节会自动生成本版与基线的指标差值，回答“比上一版好了多少、凭什么”。",
            "",
        ]
    lines = [
        "## 4. 与上一版对比",
        "",
        "| 指标 | 上一版 | 本版 | 变化 |",
        "| --- | --- | --- | --- |",
    ]
    for key, label, kind in _COMPARE_ROWS:
        old = float(previous.get(key, 0.0))
        new = float(summary.get(key, 0.0))
        delta = f"{(new - old) * 100:+.1f} 个百分点" if kind == "pct" else f"{new - old:+.0f} ms"
        lines.append(
            f"| {label} | {_format_metric(old, kind)} | {_format_metric(new, kind)} | {delta} |"
        )
    lines.append("")
    return lines


def _render_report(
    *,
    generated_at: str,
    dataset_path: Path,
    corpus_dir: Path,
    corpus_count: int,
    settings: Settings,
    purpose: str,
    summary: dict[str, Any],
    gates: dict[str, bool],
    outcomes: Sequence[QuestionOutcome],
    previous_summary: dict[str, Any] | None,
) -> str:
    """渲染 docs/eval-report-v1.md 的完整 markdown。

    参数：
        generated_at: 生成时间（ISO 8601）。
        dataset_path: 评测集路径。
        corpus_dir: 语料目录。
        corpus_count: 语料文件数。
        settings: 应用配置（读取检索参数与模型名）。
        purpose: 本次使用的 Key 用途。
        summary: 汇总指标。
        gates: 三项门禁结果。
        outcomes: 逐题结果。
        previous_summary: 上一版 summary；None 表示首版。

    返回：
        markdown 文本。
    """

    type_text = "、".join(f"{key} {value}" for key, value in summary["by_type"].items())
    counts = summary["attribution_counts"]
    lines: list[str] = [
        "# 企业知识库问答评测报告 v1",
        "",
        f"- 生成时间：{generated_at}",
        f"- 评测集：`{dataset_path}`（{summary['total']} 题：{type_text}）",
        f"- 语料：`{corpus_dir}`（{corpus_count} 篇）",
        (
            f"- 参数：recall_top_k={settings.rag_recall_top_k}、"
            f"rerank_top_k={settings.rag_rerank_top_k}、"
            f"relevance_threshold={settings.rag_relevance_threshold:.2f}"
        ),
        f"- 模型：{settings.deepseek_model}（Key 用途：{purpose}）",
        "- 运行命令：`uv run python evals/run_eval.py`",
        "",
        "## 1. 验收指标",
        "",
        "| 指标 | 结果 | 目标 | 判定 |",
        "| --- | --- | --- | --- |",
        (
            "| 检索 Hit@5（期望文档进入 Top-5 的比例） | "
            f"{_ratio_text(summary['retrieval_hit_count'], summary['answerable'])} "
            f"| ≥ {TARGET_HIT_AT_5:.0%} | {_gate_text(gates['hit_at_5'])} |"
        ),
        (
            "| 引用覆盖率（返回回答通过引用校验的比例） | "
            f"{_ratio_text(summary['answered'], summary['returned'])} "
            f"| = {TARGET_CITATION_COVERAGE:.0%} | {_gate_text(gates['citation_coverage'])} |"
        ),
        (
            "| 无答案题拒答率 | "
            f"{_ratio_text(summary['no_answer_refused'], summary['unanswerable'])} "
            f"| = {TARGET_NO_ANSWER_REFUSAL:.0%} | {_gate_text(gates['no_answer_refusal'])} |"
        ),
        (
            "| 回答成功率（可回答题，诊断项） | "
            f"{_ratio_text(summary['answered'], summary['answerable'])} | — | — |"
        ),
        (
            "| 关键词命中（已返回回答含期望关键词，诊断项） | "
            f"{_ratio_text(summary['keyword_in_answer_count'], summary['answered'])} "
            "| — | — |"
        ),
        (
            f"| 平均耗时 / P95 耗时 | {summary['avg_latency_ms']} ms / "
            f"{summary['p95_latency_ms']} ms | — | — |"
        ),
        "",
        "## 2. 失败归因（检索错 / 切分错 / 生成错）",
        "",
        f"- 检索错：{
            counts[ATTRIBUTION_RETRIEVAL]
        } 题 —— 期望文档未进入检索 Top-5（召回、过滤或阈值问题）",
        f"- 切分错：{
            counts[ATTRIBUTION_CHUNKING]
        } 题 —— Top-5 片段不含期望关键词（切分粒度或排序问题）",
        f"- 生成错：{
            counts[ATTRIBUTION_GENERATION]
        } 题 —— 上下文已含答案线索，但模型拒答或引用校验未通过（含无答案题未拒答）",
        "",
    ]
    failed = [item for item in outcomes if item.attribution is not None]
    if failed:
        lines.extend(
            [
                "| 题号 | 题型 | 问题 | 归因 | 说明 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in failed:
            lines.append(
                f"| {item.question_id} | {item.qtype} | {item.question} | "
                f"{item.attribution} | {item.detail} |"
            )
        lines.append("")
    else:
        lines.extend(["本版无失败题。", ""])

    lines.extend(
        [
            "## 3. 逐题明细",
            "",
            "| 编号 | 题型 | 结果 | 检索Hit@5 | 拒答 | 逐句覆盖率 | 耗时ms | 归因 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in outcomes:
        passed = item.attribution is None
        hit = "—" if item.retrieval_hit is None else ("是" if item.retrieval_hit else "否")
        refused = "是" if item.refused else "否"
        lines.append(
            f"| {item.question_id} | {item.qtype} | {'通过' if passed else '失败'} | "
            f"{hit} | {refused} | {item.coverage:.0%} | {item.latency_ms} | "
            f"{item.attribution or '—'} |"
        )
    lines.append("")

    lines.extend(_render_compare(previous_summary, summary))

    lines.extend(["## 5. 结论", ""])
    lines.append(
        "- 验收线判定："
        f"`Hit@5 ≥ {TARGET_HIT_AT_5:.0%}` {_gate_text(gates['hit_at_5'])}；"
        f"`引用覆盖率 = {TARGET_CITATION_COVERAGE:.0%}` {_gate_text(gates['citation_coverage'])}；"
        f"`无答案题拒答率 = {TARGET_NO_ANSWER_REFUSAL:.0%}` {
            _gate_text(gates['no_answer_refusal'])
        }。"
    )
    suggestions: list[str] = []
    if counts[ATTRIBUTION_RETRIEVAL] > 0:
        suggestions.append(
            f"检索错 {counts[ATTRIBUTION_RETRIEVAL]} 题：先查 embedding 查询前缀与切分参数，"
            "再确认 RAG_RELEVANCE_THRESHOLD 没有把命中片段压掉。"
        )
    if counts[ATTRIBUTION_CHUNKING] > 0:
        suggestions.append(
            f"切分错 {counts[ATTRIBUTION_CHUNKING]} 题：检查 CHUNK_SIZE / CHUNK_OVERLAP，"
            "以及表格与长章节被切开的位置是否把答案切散。"
        )
    if counts[ATTRIBUTION_GENERATION] > 0:
        suggestions.append(
            f"生成错 {counts[ATTRIBUTION_GENERATION]} 题：检查 _RAG_RULES 提示词、修复指令，"
            "以及无答案题的阈值设置。"
        )
    if not suggestions:
        suggestions.append("本版无失败题；下一版改动后用 --compare 对比基线，确认没有退化再提交。")
    lines.extend(f"- 改进建议：{item}" for item in suggestions)
    lines.append("")
    return "\n".join(lines)


def _load_previous_summary(path: Path) -> dict[str, Any]:
    """读取上一版 JSON 报告的 summary 段。

    参数：
        path: 上一版报告 JSON 路径（evals/reports/eval_v1.json）。

    返回：
        summary 字典。

    异常：
        SystemExit: 文件读不了、不是合法 JSON 或缺少 summary 时抛出。
    """

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法读取对比基线 {path}：{exc}") from exc
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        raise SystemExit(f"对比基线缺少 summary 字段：{path}")
    return summary


def _format_row(outcome: QuestionOutcome) -> str:
    """把一道题的结果排成控制台单行。"""

    status = "通过" if outcome.attribution is None else "失败"
    return (
        f"{outcome.question_id:<9}{outcome.qtype:<13}"
        f"{status:<6}{outcome.attribution or '-':<8}{outcome.latency_ms}"
    )


async def _run(args: argparse.Namespace, settings: Settings, purpose: KeyPurpose) -> int:
    """执行一次 30 题端到端评测并写报告。

    参数：
        args: argparse 解析后的参数。
        settings: 应用配置。
        purpose: 模型调用使用的 Key 用途（离线评测默认 batch）。

    返回：
        0 表示三项门禁全部通过；1 表示有门禁未通过；2 表示输入缺失或模型调用失败。

    副作用：
        加载本地模型；建立内存 Qdrant 索引；调用真实模型 30 次以上；
        写报告文件；打印逐题与汇总。
    """

    questions = _read_dataset(args.dataset)
    corpus_files = sorted(args.corpus.glob("*.md"))
    if not corpus_files:
        print(f"语料目录没有 .md 文件：{args.corpus}", file=sys.stderr)
        return 2

    embedder = FastEmbedder()
    reranker = FastReranker()
    print("加载并预热本地模型（首次会下载模型）……")
    await embedder.warmup()
    await reranker.warmup()

    llm = DeepSeekClient(settings)
    client = AsyncQdrantClient(":memory:")
    outcomes: list[QuestionOutcome] = []
    try:
        indexer = Indexer(client, embedder, collection_name=_EVAL_COLLECTION_NAME)
        for path in corpus_files:
            # 解析是同步文件 IO：放到线程里，不阻塞脚本事件循环
            parsed = await asyncio.to_thread(load_document, path, doc_id=path.stem, version="1")
            await indexer.index_document(
                parsed,
                owner_id=PUBLIC_OWNER_ID,
                updated_at=int(path.stat().st_mtime),
            )
        print(f"已建立内存索引：{len(corpus_files)} 篇语料")

        retriever = Retriever(
            client,
            embedder,
            reranker,
            collection_name=_EVAL_COLLECTION_NAME,
            recall_top_k=args.recall_top_k,
            rerank_top_k=args.rerank_top_k,
            relevance_threshold=args.threshold,
            rewriter=LLMQueryRewriter(llm, purpose=purpose),
        )
        answerer = RagAnswerer(retriever, llm, purpose=purpose)

        print("\n编号     类型         结果  归因    耗时ms")
        for question in questions:
            started = time.perf_counter()
            # RagAnswerer.answer 不返回检索明细：单独再调一次 retrieve 算 Hit@5 与归因。
            # 两次调用参数完全一致（无 history、同 owner），重排确定，检索结果相同。
            retrieval = await retriever.retrieve(question.question, owner_id=PUBLIC_OWNER_ID)
            answer = await answerer.answer(question.question, owner_id=PUBLIC_OWNER_ID)
            latency_ms = int((time.perf_counter() - started) * 1000)
            if question.type == "unanswerable":
                outcome = _evaluate_unanswerable(question, answer, latency_ms)
            else:
                outcome = _evaluate_answerable(question, retrieval, answer, latency_ms)
            outcomes.append(outcome)
            print(_format_row(outcome))
    finally:
        await client.close()
        await llm.aclose()

    summary = _summarize(outcomes)
    gates = _gate_results(summary)
    previous_summary = _load_previous_summary(args.compare) if args.compare is not None else None
    generated_at = datetime.now(UTC).isoformat()
    report_text = _render_report(
        generated_at=generated_at,
        dataset_path=args.dataset,
        corpus_dir=args.corpus,
        corpus_count=len(corpus_files),
        settings=settings,
        purpose=purpose.value,
        summary=summary,
        gates=gates,
        outcomes=outcomes,
        previous_summary=previous_summary,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text, encoding="utf-8")
    meta = {
        "generated_at": generated_at,
        "dataset": str(args.dataset),
        "corpus": str(args.corpus),
        "recall_top_k": args.recall_top_k,
        "rerank_top_k": args.rerank_top_k,
        "relevance_threshold": args.threshold,
        "model": settings.deepseek_model,
        "key_purpose": purpose.value,
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "outcomes": [asdict(item) for item in outcomes]},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    counts = summary["attribution_counts"]
    print("\n汇总：")
    print(
        f"  检索 Hit@5        {_ratio_text(summary['retrieval_hit_count'], summary['answerable'])}"
    )
    print(f"  引用覆盖率        {_ratio_text(summary['answered'], summary['returned'])}")
    print(
        f"  无答案题拒答率    {_ratio_text(summary['no_answer_refused'], summary['unanswerable'])}"
    )
    print(f"  回答成功率        {_ratio_text(summary['answered'], summary['answerable'])}")
    print(
        f"  失败归因          检索错 {counts[ATTRIBUTION_RETRIEVAL]} / "
        f"切分错 {counts[ATTRIBUTION_CHUNKING]} / "
        f"生成错 {counts[ATTRIBUTION_GENERATION]}"
    )
    print(f"报告已写入 {args.report}")
    print(f"基线数据已写入 {args.json_output}")
    return 0 if all(gates.values()) else 1


def _parse_args() -> argparse.Namespace:
    """解析命令行参数；检索参数默认取 .env 里的 RAG_* 配置。"""

    settings = get_settings()
    parser = argparse.ArgumentParser(description="项目 B：企业知识库问答 30 题端到端评测")
    parser.add_argument("--dataset", type=Path, default=Path("evals/datasets/rag_v1.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("evals/corpus"))
    parser.add_argument("--report", type=Path, default=_DEFAULT_REPORT)
    parser.add_argument("--json-output", type=Path, default=_DEFAULT_JSON)
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--recall-top-k", type=int, default=settings.rag_recall_top_k)
    parser.add_argument("--rerank-top-k", type=int, default=settings.rag_rerank_top_k)
    parser.add_argument("--threshold", type=float, default=settings.rag_relevance_threshold)
    parser.add_argument(
        "--purpose",
        choices=[item.value for item in KeyPurpose],
        default=KeyPurpose.BATCH.value,
        help="模型 Key 用途；离线评测默认 batch，batch 不可用时可用 --purpose dev",
    )
    return parser.parse_args()


def main() -> int:
    """脚本入口：解析参数并执行端到端评测。

    返回：
        0 表示三项门禁全部通过；1 表示有门禁未通过；2 表示输入缺失或模型调用失败。
    """

    settings = get_settings()
    args = _parse_args()
    try:
        return asyncio.run(_run(args, settings, KeyPurpose(args.purpose)))
    except AppError as exc:
        print(f"执行失败（{type(exc).__name__}）：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
