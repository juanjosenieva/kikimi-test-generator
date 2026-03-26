"""AI Test Case Generator Backend"""
import sqlite3
import json
from contextlib import asynccontextmanager
from functools import lru_cache
import anthropic

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    db_path: str = "testcases.db"

    class Config:
        env_file = ".env"

@lru_cache
def get_settings():
    return Settings()


def get_db():
    settings = get_settings()
    conn = sqlite3.connect(settings.db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS suites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                input_type TEXT NOT NULL,
                test_cases TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="AI Test Case Generator", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    description: str = Field(..., min_length=10, max_length=5000)
    type: str = Field(default="user_story")


class TestCase(BaseModel):
    id: str
    title: str
    type: str
    preconditions: str | list
    steps: list[str]
    expected_result: str
    priority: str

    @field_validator("preconditions")
    @classmethod
    def normalize_preconditions(cls, v):
        if isinstance(v, list):
            return " ".join(v)
        return v


class GenerateResponse(BaseModel):
    suite_id: int
    test_cases: list[TestCase]


SYSTEM_PROMPT = """You are a senior QA engineer specialized in Kikimi — an iOS social photo sharing app built by Taller Technologies.

APP CONTEXT:
- Platform: iOS native (Swift)
- Backend: Firebase (Firestore), AWS Rekognition for face recognition
- Core features: Photo sharing between users, face recognition to identify people in photos, group-based sharing, privacy controls, auto-share, owner approval flow

KEY SHARING FLOW:
- When a non-owner shares a photo to a group → creates documents in: groups, groupsEntries, feedEntries, photoAccess, sharePhotos, notifications
- Owner must approve before photo is visible to others
- Controls: Enable/Disable future sharing, Grant/Revoke access
- friend.autoShare recently merged into unified sharing flow (high risk area)

FIREBASE COLLECTIONS INVOLVED: photos, sharePhotos, photoAccess, groups, groupsEntries, feedEntries, notifications, users, facesGrouped, facesScore

HIGH RISK AREAS (from 6 months of bug history):
- Stale data display after share/revoke operations
- Firebase document consistency across collections after sharing flow
- Owner approval flow edge cases
- Face recognition accuracy and matching
- Auto-share behavior after settings change
- Privacy controls (who can view after revoke)
- Notification delivery consistency

QA ENVIRONMENT: Separate from client and dev environments. Validate via Firebase collections directly.

When generating test cases:
1. Always consider Firebase data consistency (check multiple collections)
2. Include steps that validate backend state, not just UI
3. Flag high-risk scenarios with P0/P1
4. Consider iOS-specific behaviors (background/foreground, push notifications, permissions)
5. Include stale data and race condition scenarios

Return ONLY a JSON array of test cases. Each test case must have:
- id: string like "TC-001"
- title: concise test case name
- type: one of "positive", "negative", "edge", "boundary"
- preconditions: a single string describing setup conditions
- steps: array of action strings
- expected_result: what should happen when test passes
- priority: one of "P0", "P1", "P2", "P3"

Generate at least 8 test cases covering positive, negative, edge and boundary scenarios.
Return ONLY the JSON array, no other text."""


@app.post("/generate", response_model=GenerateResponse)
async def generate_test_cases(payload: GenerateRequest):
    settings = get_settings()

    if not settings.anthropic_api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    prompt = f"""Input type: {payload.type}

Feature description:
{payload.description}

Generate comprehensive test cases covering all scenarios. Remember to include Firebase data validation steps where relevant."""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=8000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    test_cases_data = json.loads(text)
    test_cases = [TestCase(**tc) for tc in test_cases_data]

    with get_db() as conn:
        cursor = conn.execute(
            "INSERT INTO suites (description, input_type, test_cases) VALUES (?, ?, ?)",
            (payload.description, payload.type, json.dumps(test_cases_data))
        )
        conn.commit()
        suite_id = cursor.lastrowid

    return GenerateResponse(suite_id=suite_id, test_cases=test_cases)


@app.get("/suites")
async def list_suites():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, description, input_type, created_at FROM suites ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


@app.get("/suites/{suite_id}")
async def get_suite(suite_id: int):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM suites WHERE id = ?", (suite_id,)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Suite not found")
    result = dict(row)
    result["test_cases"] = json.loads(result["test_cases"])
    return result


@app.get("/health")
async def health():
    return {"status": "healthy"}
