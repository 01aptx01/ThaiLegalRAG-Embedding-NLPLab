"""Serve the research workspace and stream results from warm inference models."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore, Event
from time import perf_counter

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .device import DEVICES
from .config import (
    DEFAULT_RETRIEVAL_CONFIG,
    DEFAULT_TYPHOON_API_CONFIG,
    DEFAULT_WEB_CONFIG,
    RetrievalConfig,
    RunConfig,
    TyphoonAPIConfig,
    WebConfig,
)
from .generation import ABSTAIN_TEXT
from .inference_generation import assess_answer, citation_audit, grounded_excerpt
from .typhoon_api import API_KEY_ENV, DEFAULT_MAX_NEW_TOKENS, MAX_NEW_TOKENS, TyphoonAPIError, TyphoonAPIGenerator

logger = logging.getLogger(__name__)


def _structured_result(question: str, event: dict, corpus) -> dict:
    """Shape every generated result into the stable, citation-safe API contract."""
    prompt_ids = event.get("prompt_ids")
    if not isinstance(prompt_ids, list):
        prompt_ids = []
    raw_answer = event.get("raw_answer")
    if "raw_answer" not in event:
        # Keep compatibility with small custom generators that still expose
        # their model text in the older ``answer`` field.
        raw_answer = event.get("answer")

    draft = event.get("draft_answer", raw_answer)
    answer, legal_citations, answer_issue = assess_answer(draft, question, prompt_ids, corpus)
    cited_ids, invalid_ids = citation_audit(draft, prompt_ids, corpus)
    if event.get("invalid_source_number"):
        answer, legal_citations, answer_issue = ABSTAIN_TEXT, [], "invalid_citations"
    if raw_answer is None and not prompt_ids and event.get("answer_issue"):
        answer_issue = event["answer_issue"]

    return {
        **event,
        "type": "result",
        "question": question,
        "answer": answer,
        "raw_answer": raw_answer,
        "insufficient_data": answer == ABSTAIN_TEXT,
        "answer_issue": answer_issue,
        "legal_citations": legal_citations,
        "prompt_ids": prompt_ids,
        "omitted_ids": event.get("omitted_ids", []),
        "cited_ids": cited_ids,
        "invalid_ids": invalid_ids,
        "input_tokens": event.get("input_tokens"),
        "output_tokens": event.get("output_tokens"),
        "generation_ms": event.get("generation_ms"),
        "ttft_ms": event.get("ttft_ms"),
    }


class InferenceRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    methods: list[str] = Field(min_length=1, max_length=4)
    generate: bool = True

    @field_validator("question")
    @classmethod
    def trim_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must contain text")
        return value.strip()

    @field_validator("methods")
    @classmethod
    def unique_methods(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("methods must be unique")
        return value


def _event_stream(index, generator, query, cancelled, retrieval: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG):
    for method in query.methods:
        if cancelled.is_set():
            return
        try:
            started = perf_counter()
            ranked = index.search(query.question, method, limit=retrieval.rank_k)
            retrieval_ms = (perf_counter() - started) * 1000
            evidence = []
            for statute_id in ranked:
                row = index.corpus[statute_id]
                evidence.append({
                    "id": statute_id, "law_name": row["law_name"],
                    "section_num": str(row["section_num"]), "text": row["section_content"],
                })
            yield {
                "type": "retrieval", "method": method, "evidence": evidence,
                "retrieved_ids": ranked, "retrieval_ms": round(retrieval_ms, 1),
            }
            if not query.generate:
                yield {
                    "type": "result", "method": method, "question": query.question,
                    "answer": None, "raw_answer": None, "insufficient_data": None,
                    "legal_citations": [],
                    "prompt_ids": [], "omitted_ids": [], "cited_ids": [], "invalid_ids": [],
                    "input_tokens": None, "output_tokens": None, "generation_ms": None, "ttft_ms": None,
                }
                continue
            with closing(generator.events(query.question, ranked[:retrieval.top_k], index.corpus, cancelled)) as events:
                for event in events:
                    if event.get("type") == "result":
                        result = _structured_result(query.question, event, index.corpus)
                        draft_citation_ids = [row["id"] for row in result["legal_citations"]]
                        if result["legal_citations"]:
                            verifier = getattr(generator, "verify_answer", None)
                            issue = "unsupported_answer" if callable(verifier) else "verification_failed"
                            try:
                                supported = callable(verifier) and verifier(
                                    query.question, result["answer"], result["legal_citations"],
                                )
                            except TyphoonAPIError:
                                raise
                            except Exception:
                                logger.exception("Answer verification failed")
                                supported = False
                                issue = "verification_failed"
                            if not supported:
                                result.update(
                                    answer=ABSTAIN_TEXT, insufficient_data=True,
                                    legal_citations=[], answer_issue=issue,
                                )
                        if result["answer_issue"] in {"missing_citations", "no_answer", "unsupported_answer"}:
                            excerpt = grounded_excerpt(
                                result.get("draft_answer", result["raw_answer"]), result["prompt_ids"], index.corpus,
                            )
                            finder = getattr(generator, "find_excerpt", None)
                            if excerpt is None and callable(finder):
                                try:
                                    excerpt_ids = draft_citation_ids
                                    if result["answer_issue"] == "missing_citations":
                                        excerpt_ids = result["prompt_ids"]
                                    elif result["answer_issue"] == "no_answer":
                                        excerpt_ids = result.get("candidate_ids", [])
                                    excerpt = finder(query.question, excerpt_ids, index.corpus, cancelled)
                                except TyphoonAPIError:
                                    raise
                                except Exception:
                                    logger.exception("Could not recover an excerpt from the candidate statutes")
                            verify_excerpt = getattr(generator, "verify_excerpt", None)
                            if excerpt and callable(verify_excerpt) and not cancelled.is_set():
                                if not verify_excerpt(query.question, excerpt):
                                    excerpt = None
                            if cancelled.is_set():
                                return
                            if excerpt:
                                result["grounded_excerpt"] = excerpt
                        yield result | {"method": method}
                    else:
                        yield {**event, "method": method}
        except TyphoonAPIError as error:
            if cancelled.is_set():
                return
            yield {"type": "error", "method": method, "message": str(error)}
        except Exception:
            if cancelled.is_set():
                return
            logger.exception("Inference failed for method %s", method)
            yield {"type": "error", "method": method, "message": "ประมวลผลไม่สำเร็จ ลองใหม่อีกครั้ง"}
    yield {"type": "done"}


def _read_evaluation(run_dir: Path | None) -> dict:
    if run_dir is None:
        return {"rows": [], "mode": None}
    with (run_dir / "retrieval_summary.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    manifest = run_dir / "manifest.json"
    mode = json.loads(manifest.read_text(encoding="utf-8")).get("mode") if manifest.is_file() else None
    return {"rows": rows, "mode": mode}


def create_app(
    *,
    index=None,
    generator=None,
    index_dir: Path | None = None,
    evaluation_dir: Path | None = None,
    frontend_dir: Path | None = None,
    device: str | None = None,
    generator_revision: str | None = None,
    retrieval_only: bool = False,
    max_new_tokens: int | None = None,
    web_config: WebConfig | None = None,
    typhoon_config: TyphoonAPIConfig = DEFAULT_TYPHOON_API_CONFIG,
) -> FastAPI:
    runtime_config = web_config if web_config is not None else DEFAULT_WEB_CONFIG
    configured_index_dir = (
        index_dir if index_dir is not None else web_config.index_dir if web_config is not None else None
    )
    configured_frontend_dir = (
        frontend_dir if frontend_dir is not None else web_config.frontend_dir if web_config is not None else None
    )
    runtime_device = device if device is not None else runtime_config.device

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if index is None and configured_index_dir is not None:
            from .inference_index import InferenceIndex

            app.state.index = InferenceIndex.load(configured_index_dir, device=runtime_device)
        cloud_generator = None
        if app.state.index is not None and generator is None and configured_index_dir is not None and not retrieval_only:
            if generator_revision is None:
                cloud_generator = TyphoonAPIGenerator.load(
                    max_new_tokens if max_new_tokens is not None else typhoon_config.default_max_new_tokens,
                    config=typhoon_config,
                )
                app.state.generator = cloud_generator
                if cloud_generator is None:
                    app.state.generator_hint = f"ตั้ง {typhoon_config.api_key_env} ที่ backend แล้วเริ่มเซิร์ฟเวอร์ใหม่"
                    logger.warning("%s is missing; the workspace can search without generating", typhoon_config.api_key_env)
            else:
                from .inference_generation import LiveGenerator

                app.state.generator = LiveGenerator.load(
                    device=runtime_device, revision=generator_revision,
                    max_new_tokens=max_new_tokens if max_new_tokens is not None else RunConfig.max_new_tokens,
                )
        try:
            yield
        finally:
            if cloud_generator is not None:
                cloud_generator.close()

    app = FastAPI(title="Thai Legal RAG", lifespan=lifespan)
    app.state.index = index
    app.state.generator = generator
    app.state.generator_hint = None
    worker_slot = BoundedSemaphore(1)

    @app.get("/api/status")
    def status(request: Request):
        live_index = request.app.state.index
        live_generator = request.app.state.generator
        return {
            "ready": live_index is not None,
            "methods": (
                [{"id": key, "label": label} for key, label in live_index.methods.items()]
                if live_index is not None else []
            ),
            "generator": live_generator.model_id if live_generator is not None else None,
            "generator_revision": getattr(live_generator, "revision", None),
            "generator_hint": request.app.state.generator_hint,
            "corpus_size": len(live_index.corpus) if live_index is not None else 0,
            "corpus_revision": live_index.corpus_revision if live_index is not None else None,
            "top_k": runtime_config.retrieval.top_k,
            "rank_k": runtime_config.retrieval.rank_k,
        }

    @app.get("/api/evaluate")
    def evaluate():
        try:
            return _read_evaluation(evaluation_dir)
        except (OSError, ValueError):
            logger.exception("Cannot read configured benchmark results")
            raise HTTPException(503, "อ่านผล benchmark ที่ตั้งค่าไว้ไม่ได้") from None

    @app.post("/api/infer")
    def infer(query: InferenceRequest, request: Request):
        live_index = request.app.state.index
        live_generator = request.app.state.generator
        if live_index is None:
            raise HTTPException(503, "ยังไม่มีดัชนีสำหรับค้นตัวบท")
        if any(method not in live_index.methods for method in query.methods):
            raise HTTPException(422, "Retriever ที่เลือกยังไม่พร้อมใช้งาน")
        if query.generate and live_generator is None:
            detail = request.app.state.generator_hint or "เซิร์ฟเวอร์นี้เปิดเฉพาะการค้นหลักฐาน"
            raise HTTPException(409, detail)

        cancelled = Event()

        def stream():
            if not worker_slot.acquire(blocking=False):
                yield json.dumps({"type": "error", "message": "ระบบกำลังตอบคำถามอื่น ลองใหม่อีกครั้ง"}) + "\n"
                yield '{"type":"done"}\n'
                return
            try:
                with closing(_event_stream(
                    live_index, live_generator, query, cancelled, runtime_config.retrieval,
                )) as events:
                    for event in events:
                        yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                cancelled.set()
                worker_slot.release()

        iterator = stream()

        async def chunks():
            try:
                while (chunk := await anyio.to_thread.run_sync(next, iterator, None)) is not None:
                    yield chunk
            finally:
                cancelled.set()

        class InferenceResponse(StreamingResponse):
            async def __call__(self, scope, receive, send):
                try:
                    async with anyio.create_task_group() as group:
                        async def send_stream():
                            try:
                                await self.stream_response(send)
                            finally:
                                group.cancel_scope.cancel()

                        group.start_soon(send_stream)
                        await self.listen_for_disconnect(receive)
                        cancelled.set()
                        group.cancel_scope.cancel()
                finally:
                    cancelled.set()
                    with anyio.CancelScope(shield=True):
                        await self.body_iterator.aclose()
                        await anyio.to_thread.run_sync(iterator.close)

        return InferenceResponse(
            chunks(), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    if configured_frontend_dir is not None:
        assets = configured_frontend_dir / "assets"
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        def workspace():
            return FileResponse(configured_frontend_dir / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="thai-legal-rag-web")
    commands = parser.add_subparsers(dest="command", required=True)
    web_defaults = DEFAULT_WEB_CONFIG
    typhoon_defaults = DEFAULT_TYPHOON_API_CONFIG
    build = commands.add_parser("build-index", help="prepare the corpus and search index once")
    build.add_argument("--output", type=Path, default=web_defaults.index_dir)
    build.add_argument("--corpus-revision")
    build.add_argument("--bge-revision")
    build.add_argument("--batch-size", type=int, default=web_defaults.batch_size)
    build.add_argument("--no-dense", action="store_true", help="build R1–R3 without BGE-M3")
    serve = commands.add_parser("serve", help="start the API and serve the compiled frontend")
    serve.add_argument("--index", type=Path, default=web_defaults.index_dir)
    serve.add_argument("--frontend", type=Path, default=web_defaults.frontend_dir)
    serve.add_argument("--evaluation-run", type=Path)
    serve.add_argument("--generator-revision", help="use the local Hugging Face generator at this revision")
    serve.add_argument(
        "--max-new-tokens", type=int,
        help=(f"answer budget (default: {typhoon_defaults.default_max_new_tokens} cloud, "
              f"{RunConfig.max_new_tokens} local)"),
    )
    serve.add_argument("--retrieval-only", action="store_true")
    serve.add_argument("--host", default=web_defaults.host)
    serve.add_argument("--port", type=int, default=web_defaults.port)
    for command in (build, serve):
        command.add_argument("--device", choices=tuple(DEVICES), default=web_defaults.device)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.command == "build-index":
        from .inference_index import build_index

        try:
            web_config = replace(
                web_defaults, index_dir=args.output, device=args.device, batch_size=args.batch_size,
            )
        except ValueError as error:
            parser.error(str(error))
        build_index(
            web_config.index_dir, corpus_revision=args.corpus_revision, bge_revision=args.bge_revision,
            device=web_config.device, batch_size=web_config.batch_size, include_dense=not args.no_dense,
        )
        return 0

    import uvicorn

    max_new_tokens = (
        RunConfig.max_new_tokens if args.generator_revision else typhoon_defaults.max_new_tokens
    )
    if args.max_new_tokens is not None:
        try:
            typhoon_defaults.validate_max_new_tokens(args.max_new_tokens, maximum=max_new_tokens)
        except ValueError as error:
            parser.error(str(error))

    try:
        web_config = replace(
            web_defaults, host=args.host, port=args.port, index_dir=args.index,
            frontend_dir=args.frontend, device=args.device,
        )
    except ValueError as error:
        parser.error(str(error))

    if not (args.frontend / "index.html").is_file():
        parser.error(f"Frontend build missing at {args.frontend}. Run npm ci and npm run build in frontend/.")
    if not args.index.is_dir():
        parser.error(f"Index missing at {args.index}. Run thai-legal-rag-web build-index first.")
    uvicorn.run(
        create_app(
            evaluation_dir=args.evaluation_run, generator_revision=args.generator_revision,
            retrieval_only=args.retrieval_only, max_new_tokens=args.max_new_tokens,
            web_config=web_config, typhoon_config=typhoon_defaults,
        ),
        host=web_config.host, port=web_config.port, access_log=False,
    )
    return 0
