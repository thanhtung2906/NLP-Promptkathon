"""FastAPI backend for the IELTS Writing Analyzer."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.nlp.coherence import analyze_coherence
from backend.nlp.grammar import analyze_grammar
from backend.nlp.lexical import analyze_lexical
from backend.nlp.preprocess import preprocess_text
from backend.nlp.scoring import predict_band
from backend.nlp.syntax import analyze_syntax
from backend.nlp.task_response import analyze_task_response
from backend.schemas import AnalyzeRequest, AnalyzeResponse

app = FastAPI(title="IELTS Writing Analyzer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_ESSAYS = [
    {
        "id": "task1-renewable",
        "title": "Task 1 Academic — Renewable Electricity Share (Strong)",
        "task_type": "task1",
        "prompt": (
            "The chart illustrates the percentage of electricity generated from renewable "
            "sources in four countries between 2000 and 2020. Summarize the information by "
            "selecting and reporting the main features, and make comparisons where relevant."
        ),
        "essay": (
            "The chart illustrates the proportion of electricity produced from renewable energy "
            "sources in four nations—Norway, Germany, Japan, and the United States—over a "
            "twenty-year period from 2000 to 2020.\n\n"
            "Overall, it is clear that every country experienced an upward trend in renewable "
            "electricity generation, although the pace of growth differed substantially. Norway "
            "consistently maintained the highest share throughout the period, whereas the United "
            "States recorded the smallest proportion despite steady progress.\n\n"
            "In 2000, Norway already generated approximately 75% of its electricity from "
            "renewables, and this figure rose moderately to nearly 90% by 2020. Germany achieved "
            "the most dramatic expansion: starting at roughly 10% in 2000, its renewable share "
            "increased more than fourfold to reach 45% in 2020, driven largely by investment in "
            "wind and solar infrastructure.\n\n"
            "By contrast, Japan and the United States showed more gradual growth. Japan moved "
            "from around 8% to 22%, while the United States rose from 6% to 19% over the same "
            "two decades. In summary, policy support and existing natural resources shaped each "
            "country's transition toward cleaner power generation."
        ),
    },
    {
        "id": "task2-strong",
        "title": "Task 2 — Remote Work & Urban Life (Band ~7.0+)",
        "task_type": "task2",
        "prompt": (
            "In many countries, more employees are choosing to work remotely from home rather "
            "than commuting to an office. Do the advantages of this trend outweigh the "
            "disadvantages? Give reasons for your answer and include relevant examples."
        ),
        "essay": (
            "In recent decades, advances in digital communication have enabled a growing number "
            "of professionals to work remotely rather than commuting daily to traditional offices. "
            "Although this shift presents certain challenges regarding collaboration and isolation, "
            "I believe that its advantages clearly outweigh its disadvantages for both individuals "
            "and society.\n\n"
            "First and foremost, remote work generates substantial benefits in terms of flexibility "
            "and well-being. Employees who avoid lengthy commutes save both money and several hours "
            "each week, which can be reinvested in family life, exercise, or personal development. "
            "Furthermore, companies gain access to a broader talent pool because geographic "
            "boundaries no longer restrict recruitment. For example, many technology firms report "
            "that distributed teams achieve higher retention rates and lower overhead costs compared "
            "with conventional office arrangements.\n\n"
            "Nevertheless, critics argue that working from home can weaken team cohesion and blur "
            "the boundary between professional and private life. Junior staff, in particular, may "
            "find it harder to receive informal mentorship without face-to-face interaction. However, "
            "these drawbacks can be mitigated through deliberate organizational policies, such as "
            "structured video check-ins, clear working hours, and occasional in-person retreats.\n\n"
            "In addition, reduced commuting contributes directly to environmental sustainability. "
            "When fewer vehicles travel during peak hours, traffic congestion eases and urban "
            "carbon emissions decline significantly, creating healthier cities for everyone.\n\n"
            "In conclusion, while remote employment introduces manageable difficulties related to "
            "social connection, the combined gains in productivity, work-life balance, and "
            "environmental impact make it a net positive development. Organizations that adopt "
            "thoughtful hybrid practices are well positioned to maximize these long-term rewards."
        ),
    },
    {
        "id": "task2-weak",
        "title": "Task 2 — Technology in Education (Band ~5.5 Demo)",
        "task_type": "task2",
        "prompt": (
            "Some people think that schools should replace traditional textbooks with digital "
            "devices such as tablets and laptops. To what extent do you agree or disagree?"
        ),
        "essay": (
            "Today technology is very important in education. Many student use computer and tablet "
            "in the classroom every day. In my opinion, digital device is good for learning, but "
            "textbook is also important and we should not remove all book.\n\n"
            "First, digital device help student find information fast. For example, student can "
            "discuss about many topic and watch video on the internet. This make the lesson more "
            "interesting and people like it very much. Also, the government have a plan to give "
            "more computer to school because technology is very important for the future job.\n\n"
            "However, digital device also have big problem. Many student play game on tablet and "
            "do not listen to the teacher. This is a bad thing for their education. Moreover, "
            "looking at screen for long time is bad for the eye and people feel tired. Traditional "
            "textbook do not have this problem and student can read book easily.\n\n"
            "In conclusion, technology is good and important for modern student, so school should "
            "use it carefully. But traditional textbook is still useful, so school should use both "
            "digital device and textbook together."
        ),
    },
]


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/samples")
def get_samples() -> list[dict[str, str]]:
    return SAMPLE_ESSAYS


_HISTORY_DB = Path(__file__).resolve().parent / "data" / "history.db"
_UPLOAD_DIR = Path(__file__).resolve().parent / "data" / "uploads"
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_ALLOWED_IMAGE_TYPES: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_MAX_IMAGE_BYTES = 5 * 1024 * 1024


def _is_valid_image_bytes(data: bytes) -> bool:
    return (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"GIF87a")
        or data.startswith(b"GIF89a")
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def _init_history_db() -> None:
    _HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_HISTORY_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                task_type TEXT NOT NULL,
                scoring_mode TEXT NOT NULL,
                prompt TEXT NOT NULL,
                prompt_image_url TEXT,
                essay TEXT NOT NULL,
                overall_band REAL NOT NULL,
                word_count INTEGER NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()}
        if "prompt_image_url" not in cols:
            conn.execute("ALTER TABLE analyses ADD COLUMN prompt_image_url TEXT")


def _save_history(request: AnalyzeRequest, response: AnalyzeResponse) -> None:
    _init_history_db()
    with sqlite3.connect(_HISTORY_DB) as conn:
        conn.execute(
            """
            INSERT INTO analyses (created_at, task_type, scoring_mode, prompt, prompt_image_url, essay, overall_band, word_count, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                request.task_type,
                request.scoring_mode,
                request.prompt,
                request.prompt_image_url,
                request.essay,
                response.band_prediction.scores.overall,
                response.lexical.word_count,
                response.model_dump_json(),
            ),
        )


@app.post("/api/upload-prompt-image")
async def upload_prompt_image(file: UploadFile = File(...)) -> dict[str, str]:
    ext = _ALLOWED_IMAGE_TYPES.get((file.content_type or "").lower())
    if not ext:
        raise HTTPException(status_code=400, detail="Only PNG, JPEG, WEBP, or GIF images are supported.")
    data = await file.read()
    if not data or len(data) > _MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image size must be between 1 byte and 5 MB.")
    if not _is_valid_image_bytes(data):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    filename = f"{uuid.uuid4().hex}{ext}"
    (_UPLOAD_DIR / filename).write_bytes(data)
    return {"url": f"/api/uploads/{filename}", "filename": file.filename or filename}


@app.get("/api/history")
def get_history(limit: int = 10) -> list[dict]:
    _init_history_db()
    with sqlite3.connect(_HISTORY_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, task_type, scoring_mode, prompt, prompt_image_url, essay, overall_band, word_count, result_json
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, min(limit, 50)),),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "task_type": r["task_type"],
            "scoring_mode": r["scoring_mode"],
            "prompt": r["prompt"],
            "prompt_image_url": r["prompt_image_url"],
            "essay": r["essay"],
            "overall_band": r["overall_band"],
            "word_count": r["word_count"],
            "result": json.loads(r["result_json"]),
        }
        for r in rows
    ]


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_essay(request: AnalyzeRequest) -> AnalyzeResponse:
    effective_prompt = request.prompt.strip()
    if len(effective_prompt) < 10:
        if request.prompt_image_url:
            effective_prompt = (
                "Summarize the information shown in the chart or diagram by selecting and "
                "reporting the main features, and make comparisons where relevant."
                if request.task_type == "task1"
                else "Write an IELTS Writing Task 2 essay addressing the prompt shown in the uploaded image."
            )
        else:
            raise HTTPException(
                status_code=422,
                detail="Please enter a writing prompt (at least 10 characters) or upload a prompt image.",
            )
    preprocessed = preprocess_text(request.essay)
    lexical = analyze_lexical(preprocessed)
    grammar = analyze_grammar(preprocessed)
    syntax = analyze_syntax(preprocessed)
    coherence = analyze_coherence(preprocessed)
    task_response = analyze_task_response(
        effective_prompt, preprocessed, task_type=request.task_type
    )
    band_prediction = predict_band(
        lexical,
        grammar,
        syntax,
        coherence,
        task_response,
        scoring_mode=request.scoring_mode,
        essay_text=preprocessed.cleaned_text,
    )
    response = AnalyzeResponse(
        task_type=request.task_type,
        lexical=lexical,
        grammar=grammar,
        syntax=syntax,
        coherence=coherence,
        task_response=task_response,
        band_prediction=band_prediction,
    )
    _save_history(request, response)
    return response


app.mount("/api/uploads", StaticFiles(directory=str(_UPLOAD_DIR)), name="uploads")


_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
