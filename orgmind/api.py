"""REST API for OrgMind (optional).

    pip install -r requirements-api.txt
    python -m uvicorn orgmind.api:app --host 127.0.0.1 --port 8000

Every call except ``GET /api/health`` needs ``Authorization: Bearer <token>``. Create a
token for a user with ``python scripts/manage_users.py create-token <user> <name>``.
Access follows the same roles as the web interface (viewer < editor < admin per organization).
Interactive documentation: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import time

from . import __version__, analytics, audit, auth, cache, quota, service
from .compare import compare_documents
from .config import MAX_UPLOAD_BYTES, SUPPORTED_EXTENSIONS
from .database import (
    delete_document,
    get_document,
    initialize_database,
    list_documents,
)
from .facts import extract_document_facts
from .ingest import ingest_file
from .security import UploadValidationError

app = FastAPI(title="OrgMind AI API", version=__version__)
_bearer = HTTPBearer(auto_error=False)
# Same setting as the web interface (ORGMIND_ASK_LIMIT_PER_MINUTE); it used to be fixed at 30 here.
ASK_LIMIT_PER_MINUTE = service.rate_limit_per_minute()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    include_inactive: bool = False
    use_cache: bool = True
    history: list[dict[str, str]] | None = Field(default=None, max_length=6)


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict[str, Any]:
    initialize_database()
    user = auth.authenticate_token(credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(401, "توکن نامعتبر است.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_role(user: dict[str, Any], organization_id: str, minimum: str) -> None:
    if not auth.has_role(user, organization_id, minimum):
        # The same answer for «no such organization» and «not yours»: do not leak which ids exist.
        raise HTTPException(403, "دسترسی کافی به این سازمان نداری.")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/organizations")
def organizations(user: dict = Depends(current_user)) -> list[dict[str, Any]]:
    return auth.list_user_organizations(user)


@app.get("/api/organizations/{organization_id}/documents")
def documents(organization_id: str, user: dict = Depends(current_user)) -> list[dict[str, Any]]:
    require_role(user, organization_id, "viewer")
    return [{k: v for k, v in doc.items() if k != "stored_path"} for doc in list_documents(organization_id)]


@app.get("/api/me")
def me(user: dict = Depends(current_user)) -> dict[str, Any]:
    """The token's user with usage limits and what is left of them."""
    return {"username": user["username"], "is_admin": user["is_admin"], "quota": quota.status(user)}


@app.post("/api/organizations/{organization_id}/ask")
def ask(organization_id: str, body: AskRequest, user: dict = Depends(current_user)) -> dict[str, Any]:
    require_role(user, organization_id, "viewer")
    try:
        return service.ask(
            user, organization_id, body.question, history=body.history,
            include_inactive=body.include_inactive, use_cache=body.use_cache,
            channel="api", rate_limit=ASK_LIMIT_PER_MINUTE,
        )
    except service.AskDenied as exc:
        raise HTTPException(429 if exc.code in {"rate", "daily", "monthly"} else 403, exc.message) from exc


@app.get("/api/organizations/{organization_id}/stats")
def stats(organization_id: str, days: int = 30, user: dict = Depends(current_user)) -> dict[str, Any]:
    """Usage summary plus the questions the documents could not answer (knowledge gaps)."""
    require_role(user, organization_id, "admin")
    days = max(1, min(days, 365))
    return {
        "summary": analytics.summary(organization_id, days),
        "knowledge_gaps": analytics.knowledge_gaps(organization_id, days),
        "top_documents": analytics.top_documents(organization_id, days),
    }


@app.post("/api/organizations/{organization_id}/documents", status_code=201)
async def upload_document(
    organization_id: str,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    legal_status: str = Form("active"),
    approved_at: str | None = Form(None),
    doc_number: str | None = Form(None),
    replaces_document_id: str | None = Form(None),
    user: dict = Depends(current_user),
) -> dict[str, Any]:
    require_role(user, organization_id, "editor")
    name = Path(file.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"فرمت {suffix or 'نامشخص'} پشتیبانی نمی‌شود.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            temp_path, size = Path(handle.name), 0
            while block := await file.read(1 << 20):
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "حجم فایل از سقف مجاز بیشتر است.")
                handle.write(block)
        result = ingest_file(
            organization_id=organization_id, file_path=temp_path, title=title or Path(name).stem,
            original_filename=name, legal_status=legal_status, approved_at=approved_at,
            doc_number=doc_number, replaces_document_id=replaces_document_id,
        )
    except (UploadValidationError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)
    audit.log_event("upload", username=f"api:{user['username']}", organization_id=organization_id,
                    detail=f"{name} → {result['status']}")
    document = result.get("document") or {}
    return {"status": result["status"], "document_id": document.get("id"),
            "chunks": result.get("chunk_count", 0), "warnings": result.get("warnings", [])}


@app.delete("/api/organizations/{organization_id}/documents/{document_id}")
def remove_document(organization_id: str, document_id: str, user: dict = Depends(current_user)) -> dict[str, str]:
    require_role(user, organization_id, "admin")
    removed = delete_document(organization_id, document_id)
    if removed is None:
        raise HTTPException(404, "سند پیدا نشد.")
    Path(removed["stored_path"]).unlink(missing_ok=True)
    cache.clear_cache(organization_id)
    audit.log_event("delete_document", username=f"api:{user['username']}",
                    organization_id=organization_id, detail=removed["title"])
    return {"status": "deleted"}


@app.get("/api/organizations/{organization_id}/documents/{document_id}/facts")
def facts(organization_id: str, document_id: str, user: dict = Depends(current_user)) -> list[dict[str, Any]]:
    require_role(user, organization_id, "viewer")
    if get_document(organization_id, document_id) is None:
        raise HTTPException(404, "سند پیدا نشد.")
    return extract_document_facts(organization_id, document_id)


@app.get("/api/organizations/{organization_id}/compare")
def compare(organization_id: str, old: str, new: str, user: dict = Depends(current_user)) -> dict[str, Any]:
    require_role(user, organization_id, "viewer")
    for doc_id in (old, new):
        if get_document(organization_id, doc_id) is None:
            raise HTTPException(404, f"سند پیدا نشد: {doc_id}")
    result = compare_documents(organization_id, old, new)
    result["modified"] = [{k: v for k, v in item.items() if k != "ops"} for item in result["modified"]]
    return result
