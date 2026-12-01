"""REST API tests. Each scenario runs in its own process so the data directory is chosen
before orgmind.config is imported (same approach as the dashboard tests)."""
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    HAVE_API = True
except Exception:  # pragma: no cover
    HAVE_API = False

ROOT = Path(__file__).resolve().parent.parent

PRELUDE = """
import io, os, sys, json
sys.path.insert(0, {root!r})
from fastapi.testclient import TestClient
from orgmind import auth, audit, service
from orgmind.database import create_organization, initialize_database, insert_document
import orgmind.api as api

initialize_database()
client = TestClient(api.app)
org_a = create_organization("سازمان الف")
org_b = create_organization("سازمان ب")
users = {{}}
for name, role, admin in (("viewer", "viewer", False), ("editor", "editor", False), ("boss", "admin", False), ("root", None, True)):
    uid = auth.create_user(name, "password123", is_admin=admin)
    if role:
        auth.grant_access(uid, org_a, role)
    users[name] = {{"Authorization": "Bearer " + auth.create_api_token(uid, "t-" + name)}}

def seed(org, doc_id="d1", text="هر کارمند ۲۴ روز مرخصی استحقاقی دارد."):
    insert_document(
        {{"id": doc_id, "organization_id": org, "title": "آیین‌نامه " + doc_id, "original_filename": "a.txt",
         "stored_path": "/nonexistent/a.txt", "file_extension": ".txt", "sha256": "h" + doc_id, "status": "indexed", "version": 1}},
        [{{"chunk_index": 0, "page_number": 1, "section_label": "ماده 5", "content": text, "extraction_method": "text"}}],
    )
"""


def run_scenario(body):
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, ORGMIND_DATA_DIR=tmp, ORGMIND_PBKDF2_ITERATIONS="1000",
                   ORGMIND_EMBED_MODEL="", PYTHONIOENCODING="utf-8")
        env.pop("ORGMIND_REQUIRE_LOGIN", None)
        code = PRELUDE.format(root=str(ROOT)) + textwrap.dedent(body)
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=180)


@unittest.skipUnless(HAVE_API, "fastapi / httpx are not installed")
class ApiTests(unittest.TestCase):

    def assertScenario(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stdout[-1500:] + proc.stderr[-3000:])

    def test_authentication(self):
        self.assertScenario(run_scenario("""
            assert client.get("/api/health").json()["status"] == "ok"                    # public
            assert client.get("/api/organizations").status_code == 401                   # no token
            assert client.get("/api/organizations", headers={"Authorization": "Bearer omk_wrong"}).status_code == 401
            assert client.get("/api/organizations", headers={"Authorization": "Bearer something"}).status_code == 401
            r = client.get("/api/organizations", headers=users["viewer"])
            assert r.status_code == 200 and [o["name"] for o in r.json()] == ["سازمان الف"], r.json()
            assert len(client.get("/api/organizations", headers=users["root"]).json()) == 2
        """))

    def test_tokens_can_be_revoked_and_disabled_users_are_locked_out(self):
        self.assertScenario(run_scenario("""
            tokens = auth.list_api_tokens()
            assert all("token_hash" not in t for t in tokens)
            viewer_token = [t for t in tokens if t["username"] == "viewer"][0]
            assert client.get("/api/organizations", headers=users["viewer"]).status_code == 200
            assert auth.revoke_api_token(viewer_token["id"])
            assert client.get("/api/organizations", headers=users["viewer"]).status_code == 401
            uid = [u["id"] for u in auth.list_users() if u["username"] == "editor"][0]
            auth.set_user_active(uid, False)
            assert client.get("/api/organizations", headers=users["editor"]).status_code == 401
        """))

    def test_organization_isolation_and_roles(self):
        self.assertScenario(run_scenario("""
            seed(org_a); seed(org_b, "d2")
            v = users["viewer"]
            assert client.get(f"/api/organizations/{org_a}/documents", headers=v).status_code == 200
            assert client.get(f"/api/organizations/{org_b}/documents", headers=v).status_code == 403   # not a member
            assert client.get("/api/organizations/does-not-exist/documents", headers=v).status_code == 403  # same answer: no id probing
            docs = client.get(f"/api/organizations/{org_a}/documents", headers=v).json()
            assert docs and all("stored_path" not in d for d in docs)                       # internal path never leaks
            up = {"file": ("a.txt", b"hello world " * 20, "text/plain")}
            assert client.post(f"/api/organizations/{org_a}/documents", headers=v, files=up).status_code == 403
            assert client.delete(f"/api/organizations/{org_a}/documents/d1", headers=users["editor"]).status_code == 403
            assert client.post(f"/api/organizations/{org_a}/ask", headers=users["root"], json={"question": "مرخصی چند روز است"}).status_code == 200
        """))

    def test_ask_returns_answer_sources_and_uses_the_cache(self):
        self.assertScenario(run_scenario("""
            seed(org_a)
            calls = []
            def fake_answer(org, question, **kw):
                calls.append(question)
                return {"status": "answered", "answer": "۲۴ روز [S1]", "sources": [{"source_id": "S1"}], "confidence": "high", "warnings": []}
            service.answer_question = fake_answer
            url, h = f"/api/organizations/{org_a}/ask", users["viewer"]
            first = client.post(url, headers=h, json={"question": "مرخصی چند روز است؟"}).json()
            second = client.post(url, headers=h, json={"question": "مرخصی چند روز است"}).json()
            assert first["cached"] is False and second["cached"] is True and len(calls) == 1, (first, second, calls)
            third = client.post(url, headers=h, json={"question": "مرخصی چند روز است؟", "use_cache": False}).json()
            assert third["cached"] is False and len(calls) == 2
            followup = client.post(url, headers=h, json={"question": "و برای پاره‌وقت‌ها؟", "history": [{"question": "q", "answer": "a"}]}).json()
            assert followup["cached"] is False and len(calls) == 3           # follow-ups are never cached
            assert client.post(url, headers=h, json={"question": "ab"}).status_code == 422   # too short
            assert any(e["action"] == "ask" and e["username"] == "api:viewer" for e in audit.list_events(20))
        """))

    def test_rate_limit(self):
        self.assertScenario(run_scenario("""
            seed(org_a)
            api.ASK_LIMIT_PER_MINUTE = 2
            service.answer_question = lambda org, q, **kw: {"status": "no_evidence", "answer": "x", "sources": []}
            url, h = f"/api/organizations/{org_a}/ask", users["viewer"]
            codes = [client.post(url, headers=h, json={"question": f"سؤال شماره {i}"}).status_code for i in range(4)]
            assert codes == [200, 200, 429, 429], codes
        """))

    def test_upload_replace_and_delete(self):
        self.assertScenario(run_scenario("""
            e, boss = users["editor"], users["boss"]
            url = f"/api/organizations/{org_a}/documents"
            text1 = "ماده 1 - مرخصی استحقاقی بیست روز است و همه کارمندان از آن بهره‌مندند.".encode()
            r = client.post(url, headers=e, files={"file": ("rules.txt", text1, "text/plain")}, data={"title": "آیین‌نامه", "approved_at": "1402/01/01"})
            assert r.status_code == 201 and r.json()["status"] == "indexed" and r.json()["chunks"] >= 1, r.text
            first_id = r.json()["document_id"]
            text2 = "ماده 1 - مرخصی استحقاقی بیست و چهار روز است و همه کارمندان از آن بهره‌مندند.".encode()
            r2 = client.post(url, headers=e, files={"file": ("rules2.txt", text2, "text/plain")}, data={"replaces_document_id": first_id})
            assert r2.status_code == 201, r2.text
            docs = {d["id"]: d for d in client.get(url, headers=e).json()}
            assert docs[first_id]["legal_status"] == "superseded" and docs[r2.json()["document_id"]]["version"] == 2
            assert client.post(url, headers=e, files={"file": ("a.exe", b"MZ", "application/octet-stream")}).status_code == 415
            assert client.post(url, headers=e, files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")}).status_code == 422
            assert client.post(url, headers=e, files={"file": ("x.txt", text1, "text/plain")}, data={"replaces_document_id": "nope"}).status_code == 422
            assert client.delete(f"{url}/{first_id}", headers=boss).status_code == 200
            assert client.delete(f"{url}/{first_id}", headers=boss).status_code == 404
            assert first_id not in {d["id"] for d in client.get(url, headers=e).json()}
        """))

    def test_upload_size_limit(self):
        self.assertScenario(run_scenario("""
            api.MAX_UPLOAD_BYTES = 1000
            url = f"/api/organizations/{org_a}/documents"
            r = client.post(url, headers=users["editor"], files={"file": ("big.txt", b"x" * 5000, "text/plain")})
            assert r.status_code == 413, r.status_code
            assert client.get(url, headers=users["editor"]).json() == []
        """))

    def test_facts_and_compare_endpoints(self):
        self.assertScenario(run_scenario("""
            seed(org_a, "old", "کارمند باید ظرف ۳ روز گزارش دهد.")
            seed(org_a, "new", "کارمند باید ظرف ۵ روز گزارش دهد.")
            seed(org_b, "other", "متن سازمان دیگر")
            v = users["viewer"]
            facts = client.get(f"/api/organizations/{org_a}/documents/old/facts", headers=v).json()
            assert facts and facts[0]["kind"] == "duration" and facts[0]["value"] == 3.0, facts
            assert client.get(f"/api/organizations/{org_a}/documents/nope/facts", headers=v).status_code == 404
            assert client.get(f"/api/organizations/{org_a}/documents/other/facts", headers=v).status_code == 404   # other org's doc
            cmp = client.get(f"/api/organizations/{org_a}/compare", params={"old": "old", "new": "new"}, headers=v).json()
            assert cmp["summary"]["modified"] == 1 and "ops" not in cmp["modified"][0], cmp
            assert client.get(f"/api/organizations/{org_a}/compare", params={"old": "old", "new": "other"}, headers=v).status_code == 404
        """))


    def test_questions_are_logged_and_stats_are_admin_only(self):
        self.assertScenario(run_scenario("""
            seed(org_a)
            def fake_answer(org, question, **kw):
                if "نیست" in question:
                    return {"status": "no_evidence", "answer": "x", "sources": []}
                return {"status": "answered", "answer": "۲۴ روز [S1]", "confidence": "high", "warnings": [],
                        "sources": [{"source_id": "S1", "document_id": "d1"}], "verification": {"cited": ["S1"]}}
            service.answer_question = fake_answer
            url, v = f"/api/organizations/{org_a}/ask", users["viewer"]
            client.post(url, headers=v, json={"question": "مرخصی چند روز است؟"})
            client.post(url, headers=v, json={"question": "مرخصی چند روز است"})                  # served from the cache
            client.post(url, headers=v, json={"question": "حق ماموریت در اسناد نیست؟"})
            stats_url = f"/api/organizations/{org_a}/stats"
            assert client.get(stats_url, headers=v).status_code == 403                          # viewers cannot read stats
            assert client.get(stats_url, headers=users["editor"]).status_code == 403
            data = client.get(stats_url, headers=users["boss"]).json()
            s = data["summary"]
            assert (s["total"], s["answered"], s["no_evidence"], s["cached"]) == (3, 2, 1, 1), s
            assert [g["question"] for g in data["knowledge_gaps"]] == ["حق ماموریت در اسناد نیست؟"], data["knowledge_gaps"]
            assert data["top_documents"][0]["title"] == "آیین‌نامه d1" and data["top_documents"][0]["count"] == 2
            from orgmind import analytics
            assert {r["username"] for r in analytics.recent_questions(org_a, 10)} == {"api:viewer"}
        """))


if __name__ == "__main__":
    unittest.main()
