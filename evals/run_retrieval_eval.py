# 文件：evals/run_retrieval_eval.py
"""步骤 2.4 的 30 题检索评测脚本。

职责：
    把 evals/corpus 下的文档解析、切分、编码并写入内存 Qdrant，再用
    evals/datasets/rag_v1.jsonl 的 30 道题跑检索与重排，输出：
    重排前/后的 Hit@5、召回覆盖率、无答案题拒答率、最高相关度分数（用于调阈值）。

边界：
    不调用大模型（不消耗 DeepSeek Key），不写持久化 Qdrant 集合；
    不做 LLM-as-Judge 忠实度评分（2.5 / 6.1 负责）。

依赖：
    qdrant-client、pydantic；app.core.config；app.rag.loader / embedder / reranker /
    indexer / retriever。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator
from qdrant_client import AsyncQdrantClient

from app.core.config import get_settings
from app.rag.embedder import FastEmbedder
from app.rag.indexer import PUBLIC_OWNER_ID, Indexer
from app.rag.loader import load_document
from app.rag.reranker import FastReranker
from app.rag.retriever import RetrievalResult, RetrievedChunk, Retriever

# 总纲步骤 2.4 的验收线：Hit@5 >= 85%，无答案题 100% 返回空结果。
TARGET_HIT_AT_5: Final[float] = 0.85
TARGET_NO_ANSWER_ACCURACY: Final[float] = 1.0
# 评测集固定 30 题：数量变化必须显式改代码，避免漏题还显示通过。
EXPECTED_QUESTION_COUNT: Final[int] = 30
# 重排前后对比统一看 Top-5：与线上 rerank_top_k 默认值一致。
_COMPARE_TOP_K: Final[int] = 5
# 内存 Qdrant 的集合名：与线上 rag_chunks 隔离，避免误写。
_EVAL_COLLECTION_NAME: Final[str] = "rag_eval"


class EvalQuestion(BaseModel):
    """评测集中的一道题，字段与总纲 6.4 的 rag_v1.jsonl 格式一致。

    Attributes:
        id: 题目编号，形如 rag-001。
        question: 用户问题。
        expected_keywords: 期望出现在回答中的关键词（2.5/6.1 用来评生成，本题只保留）。
        expected_doc_ids: 期望命中的语料文档 ID；无答案题为空列表。
        type: 题型：fact / compare / multi_hop / unanswerable。
        difficulty: 难度：easy / medium / hard。
    """

    id: str = Field(pattern=r"^rag-\d{3}$")
    question: str = Field(min_length=1, max_length=500)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_doc_ids: list[str] = Field(default_factory=list)
    type: Literal["fact", "compare", "multi_hop", "unanswerable"]
    difficulty: Literal["easy", "medium", "hard"]

    # @model_validator(mode="after")：pydantic 装饰器，在字段校验完成后执行；
    # 执行时机：每道题反序列化结束时，检查 type 与 expected_doc_ids 是否自洽
    @model_validator(mode="after")
    def _check_expected_docs(self) -> EvalQuestion:
        """校验无答案题与可回答题的 expected_doc_ids 是否自洽。

        返回：
            校验通过的自身实例。

        异常：
            ValueError: 无答案题带了期望文档，或可回答题没给期望文档时抛出。
        """

        if self.type == "unanswerable" and self.expected_doc_ids:
            raise ValueError(f"{self.id}: 无答案题不能设置 expected_doc_ids")
        if self.type != "unanswerable" and not self.expected_doc_ids:
            raise ValueError(f"{self.id}: 可回答题必须设置 expected_doc_ids")
        return self


@dataclass(frozen=True, slots=True)
class QuestionOutcome:
    """一道题的评测结果。

    Attributes:
        question_id: 题目编号。
        qtype: 题型。
        recall_hit: 期望文档是否出现在向量召回 Top-20；无答案题为 None。
        before_hit: 期望文档是否出现在向量召回 Top-5（重排前）；无答案题为 None。
        after_hit: 期望文档是否出现在重排 Top-5（阈值筛选前）；无答案题为 None。
        final_ok: 最终是否通过：可回答题 = 阈值筛选后的 Top-5 命中；无答案题 = 返回空。
        top1_relevance: 重排最高相关概率；没有候选时为 None。
        latency_ms: 本次 retrieve 的耗时（毫秒）。
    """

    question_id: str
    qtype: str
    recall_hit: bool | None
    before_hit: bool | None
    after_hit: bool | None
    final_ok: bool
    top1_relevance: float | None
    latency_ms: int


def _load_dataset(path: Path) -> list[EvalQuestion]:
    """读取并校验评测集 jsonl。

    参数：
        path: 评测集路径；每行一个 JSON 对象。

    返回：
        题目列表，长度必须等于 EXPECTED_QUESTION_COUNT 且 id 不重复。

    异常：
        SystemExit: 某行不合法、题数不对或 id 重复时抛出，便于脚本直接退出。
    """

    questions: list[EvalQuestion] = []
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


def _doc_ids(chunks: Sequence[RetrievedChunk]) -> set[str]:
    """取出片段列表涉及的文档 ID 集合。

    参数：
        chunks: 任意片段序列。

    返回：
        文档 ID 集合；序列为空时返回空集合。
    """

    return {chunk.doc_id for chunk in chunks}


def _evaluate(question: EvalQuestion, result: RetrievalResult, latency_ms: int) -> QuestionOutcome:
    """按一道题的题型计算命中情况。

    参数：
        question: 评测题。
        result: retriever.retrieve 的返回值。
        latency_ms: 本次检索耗时。

    返回：
        QuestionOutcome；无答案题的三个 hit 字段为 None。
    """

    top1 = result.ranked[0].rerank_score if result.ranked else None
    if question.type == "unanswerable":
        return QuestionOutcome(
            question_id=question.id,
            qtype=question.type,
            recall_hit=None,
            before_hit=None,
            after_hit=None,
            # 无答案题只有在阈值把全部候选筛掉、chunks 为空时才算通过
            final_ok=len(result.chunks) == 0,
            top1_relevance=top1,
            latency_ms=latency_ms,
        )
    expected = set(question.expected_doc_ids)
    return QuestionOutcome(
        question_id=question.id,
        qtype=question.type,
        recall_hit=bool(expected & _doc_ids(result.candidates)),
        before_hit=bool(expected & _doc_ids(result.candidates[:_COMPARE_TOP_K])),
        after_hit=bool(expected & _doc_ids(result.ranked[:_COMPARE_TOP_K])),
        final_ok=bool(expected & _doc_ids(result.chunks)),
        top1_relevance=top1,
        latency_ms=latency_ms,
    )


def _rate(numerator: int, denominator: int) -> float:
    """安全计算比例。

    参数：
        numerator: 分子。
        denominator: 分母。

    返回：
        numerator / denominator；分母为 0 时返回 0.0，避免缺题型时除零崩溃。
    """

    return numerator / denominator if denominator else 0.0


def _summarize(outcomes: Sequence[QuestionOutcome], *, threshold: float) -> dict[str, Any]:
    """聚合全部题目的指标与调阈值线索。

    参数：
        outcomes: 逐题结果。
        threshold: 本次使用的相关概率阈值。

    返回：
        可直接写入 JSON 报告的摘要字典。
    """

    answerable = [item for item in outcomes if item.qtype != "unanswerable"]
    unanswerable = [item for item in outcomes if item.qtype == "unanswerable"]
    answerable_top1 = [
        item.top1_relevance for item in answerable if item.top1_relevance is not None
    ]
    unanswerable_top1 = [
        item.top1_relevance for item in unanswerable if item.top1_relevance is not None
    ]
    return {
        "threshold": threshold,
        "total": len(outcomes),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_coverage_at_20": _rate(
            sum(bool(item.recall_hit) for item in answerable), len(answerable)
        ),
        "hit_at_5_before_rerank": _rate(
            sum(bool(item.before_hit) for item in answerable), len(answerable)
        ),
        "hit_at_5_after_rerank": _rate(
            sum(bool(item.after_hit) for item in answerable), len(answerable)
        ),
        "hit_at_5_final": _rate(sum(item.final_ok for item in answerable), len(answerable)),
        "no_answer_accuracy": _rate(sum(item.final_ok for item in unanswerable), len(unanswerable)),
        "min_top1_answerable": min(answerable_top1) if answerable_top1 else None,
        "max_top1_unanswerable": max(unanswerable_top1) if unanswerable_top1 else None,
        "avg_latency_ms": (
            round(sum(item.latency_ms for item in outcomes) / len(outcomes)) if outcomes else 0
        ),
    }


def _format_row(outcome: QuestionOutcome) -> str:
    """把一道题的结果排成一行表格。

    参数：
        outcome: 逐题结果。

    返回：
        单行文本；None 显示为 "-"，布尔值显示为 Y / N。
    """

    def mark(value: bool | None) -> str:
        if value is None:
            return "-"
        return "Y" if value else "N"

    top1 = "-" if outcome.top1_relevance is None else f"{outcome.top1_relevance:.3f}"
    return (
        f"{outcome.question_id:<9}{outcome.qtype:<13}"
        f"{mark(outcome.recall_hit):<6}{mark(outcome.before_hit):<7}"
        f"{mark(outcome.after_hit):<7}{mark(outcome.final_ok):<6}"
        f"{top1:<9}{outcome.latency_ms}"
    )


def _print_summary(summary: dict[str, Any]) -> None:
    """打印汇总指标与调阈值提示。

    参数：
        summary: _summarize 的返回值。

    返回：
        无；只写标准输出。
    """

    print("\n汇总：")
    print(f"  题目总数            {summary['total']}")
    print(f"  召回覆盖率 Hit@20   {summary['recall_coverage_at_20']:.1%}")
    print(f"  重排前 Hit@5        {summary['hit_at_5_before_rerank']:.1%}")
    print(f"  重排后 Hit@5        {summary['hit_at_5_after_rerank']:.1%}")
    print(f"  阈值后 Hit@5（达标线 {TARGET_HIT_AT_5:.0%}） {summary['hit_at_5_final']:.1%}")
    print(f"  无答案题拒答率      {summary['no_answer_accuracy']:.1%}")
    print(f"  平均耗时            {summary['avg_latency_ms']} ms")
    print(
        "  调阈值线索          可回答题最低 top1 = "
        f"{summary['min_top1_answerable']}；无答案题最高 top1 = "
        f"{summary['max_top1_unanswerable']}"
    )
    low = summary["min_top1_answerable"]
    high = summary["max_top1_unanswerable"]
    if low is not None and high is not None:
        if high < low:
            print(f"  建议：阈值放在 ({high:.3f}, {low:.3f}] 之间，例如 --threshold 调整")
        else:
            print("  警告：无答案题最高分不低于可回答题最低分，单靠阈值无法完全区分")


async def _run(args: argparse.Namespace) -> int:
    """执行一次完整评测。

    参数:
        args: argparse 解析后的命令行参数。

    返回：
        0 表示达到验收线；1 表示未达标；2 表示语料目录为空。

    副作用：
        加载本地向量/重排模型；在内存 Qdrant 中建集合；写报告文件；打印逐题结果。
    """

    dataset = _load_dataset(args.dataset)
    corpus_files = sorted(args.corpus.glob("*.md"))
    if not corpus_files:
        print(f"语料目录没有 .md 文件：{args.corpus}", file=sys.stderr)
        return 2

    embedder = FastEmbedder()
    reranker = FastReranker()
    print("加载并预热本地模型（首次会下载模型）……")
    await embedder.warmup()
    await reranker.warmup()

    client = AsyncQdrantClient(":memory:")
    outcomes: list[QuestionOutcome] = []
    try:
        indexer = Indexer(client, embedder, collection_name=_EVAL_COLLECTION_NAME)
        for path in corpus_files:
            # 解析是同步 CPU/文件 IO：放到线程里跑，不阻塞评测脚本的事件循环
            parsed = await asyncio.to_thread(load_document, path, doc_id=path.stem, version="1")
            # 用文件修改时间充当更新时间：让 payload 的 updated_at 有值可查
            indexed = await indexer.index_document(
                parsed,
                owner_id=PUBLIC_OWNER_ID,
                updated_at=int(path.stat().st_mtime),
            )
            print(
                f"入库 {path.name}: {indexed.total_chunks} 块"
                f"（本次编码 {indexed.embedded_chunks} 块）"
            )

        retriever = Retriever(
            client,
            embedder,
            reranker,
            collection_name=_EVAL_COLLECTION_NAME,
            recall_top_k=args.recall_top_k,
            rerank_top_k=args.rerank_top_k,
            relevance_threshold=args.threshold,
        )
        print("\n编号     类型         召回  重排前 重排后 最终  最高分   耗时ms")
        for question in dataset:
            started = time.perf_counter()
            retrieval = await retriever.retrieve(question.question, owner_id=PUBLIC_OWNER_ID)
            latency_ms = int((time.perf_counter() - started) * 1000)
            outcome = _evaluate(question, retrieval, latency_ms)
            outcomes.append(outcome)
            print(_format_row(outcome))
    finally:
        await client.close()

    summary = _summarize(outcomes, threshold=args.threshold)
    _print_summary(summary)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "corpus": str(args.corpus),
        "recall_top_k": args.recall_top_k,
        "rerank_top_k": args.rerank_top_k,
        "summary": summary,
        "outcomes": [asdict(item) for item in outcomes],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"报告已写入 {args.output}")

    passed = (
        summary["hit_at_5_final"] >= TARGET_HIT_AT_5
        and summary["no_answer_accuracy"] >= TARGET_NO_ANSWER_ACCURACY
    )
    return 0 if passed else 1


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数；检索参数默认取 .env 里的 RAG_* 配置。

    参数：
        argv: 命令行参数列表；None 表示使用 sys.argv[1:]。

    返回：
        argparse.Namespace。

    副作用：
        调用 get_settings() 读取 .env；.env 不合法时会直接抛 ValidationError。
    """

    settings = get_settings()
    parser = argparse.ArgumentParser(description="2.4 检索与重排 30 题评测")
    parser.add_argument("--dataset", type=Path, default=Path("evals/datasets/rag_v1.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("evals/corpus"))
    parser.add_argument("--recall-top-k", type=int, default=settings.rag_recall_top_k)
    parser.add_argument("--rerank-top-k", type=int, default=settings.rag_rerank_top_k)
    parser.add_argument("--threshold", type=float, default=settings.rag_relevance_threshold)
    parser.add_argument("--output", type=Path, default=Path("evals/reports/retrieval_eval.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """脚本入口：解析参数并执行评测。

    参数：
        argv: 命令行参数；None 表示用 sys.argv[1:]。

    返回：
        0 表示达到验收线；1 表示未达标；2 表示输入缺失。

    异常：
        SystemExit: 评测集格式或数量不合法时由 _load_dataset 抛出。
    """

    args = _parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
