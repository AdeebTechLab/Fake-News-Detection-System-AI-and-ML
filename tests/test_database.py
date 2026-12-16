"""MongoDB phase tests with a fake in-memory Mongo layer.

No real MongoDB, Gemini, or network is used.  Run: python -m pytest -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from src.database import SignalLensDatabase, screen_safe, valid_id  # noqa: E402

REAL_STYLE = (
    "The finance minister told parliament on Monday that the budget "
    "deficit narrowed during the last quarter, according to official "
    "figures released by the statistics bureau. Economists said tax "
    "revenue rose while public spending remained broadly unchanged."
)
# Removed-script samples built from code points (never typed literally).
REMOVED = "".join(chr(c) for c in (0x0A2A, 0x0A70, 0x0A1C, 0x0A3E, 0x0A2C, 0x0A40))


class FakeCursor(list):
    def sort(self, key, direction):
        return FakeCursor(sorted(
            self, key=lambda d: str(d.get(key)), reverse=direction < 0))

    def skip(self, n):
        return FakeCursor(self[n:])

    def limit(self, n):
        return FakeCursor(self[:n])


class FakeCollection:
    def __init__(self):
        self.docs = []
        self.indexes = []
        self._seq = 0

    def create_index(self, key, **kwargs):
        self.indexes.append((key, kwargs))
        return key

    def insert_one(self, doc):
        self._seq += 1
        doc = dict(doc)
        doc.setdefault("_id", f"{self._seq:024x}")
        self.docs.append(doc)

        class Result:
            inserted_id = doc["_id"]
        return Result()

    def update_one(self, query, update):
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                doc.update(update.get("$set", {}))
        return None

    def find(self, query=None):
        query = query or {}
        return FakeCursor([d for d in self.docs
                           if all(d.get(k) == v for k, v in query.items())])

    def find_one(self, query):
        rows = self.find(query)
        return rows[0] if rows else None

    def count_documents(self, query=None):
        return len(self.find(query or {}))


class FakeDB:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        return self.collections.setdefault(name, FakeCollection())


def fake_database():
    return SignalLensDatabase(db=FakeDB())


def client_with(database):
    app = create_app(evidence=False, database=database)
    app.config["TESTING"] = True
    return app.test_client()


# ----------------------------------------------------------------------
def test_no_mongodb_app_runs_and_reports_honestly():
    database = SignalLensDatabase(uri="")
    client = client_with(database)
    health = client.get("/api/health").get_json()
    assert health["storage"]["configured"] is False
    assert health["storage"]["connected"] is False
    data = client.post("/api/predict", json={"text": REAL_STYLE}).get_json()
    assert data["prediction"] in {"REAL", "FAKE"}
    assert data["analysis_id"] is None
    assert data["storage"] == {"saved": False, "configured": False}
    history = client.get("/api/history").get_json()
    assert history["items"] == [] and history["total"] == 0
    assert client.get("/api/analysis/" + "a" * 24).status_code == 503
    assert client.post("/api/analysis/" + "a" * 24 + "/feedback",
                       json={"corrected_status": "REAL"}).status_code == 503


def test_mongodb_down_degrades_without_crash():
    class BrokenCollection(FakeCollection):
        def insert_one(self, doc):
            raise RuntimeError("connection refused")

        def create_index(self, key, **kwargs):
            raise RuntimeError("connection refused")

    class BrokenDB(FakeDB):
        def __getitem__(self, name):
            return self.collections.setdefault(name, BrokenCollection())

    database = SignalLensDatabase(db=BrokenDB())
    client = client_with(database)
    data = client.post("/api/predict", json={"text": REAL_STYLE}).get_json()
    assert data["prediction"] in {"REAL", "FAKE"}
    assert data["analysis_id"] is None


def test_save_history_detail_feedback_flow():
    database = fake_database()
    client = client_with(database)
    data = client.post(
        "/api/predict",
        json={"headline": "Budget deficit narrows", "text": REAL_STYLE},
    ).get_json()
    analysis_id = data["analysis_id"]
    assert valid_id(analysis_id)
    assert data["storage"]["saved"] is True

    history = client.get("/api/history?page=1&page_size=10").get_json()
    assert history["total"] == 1
    assert history["items"][0]["headline"] == "Budget deficit narrows"
    assert "input_text" not in history["items"][0]
    assert "input_hash" not in history["items"][0]

    detail = client.get(f"/api/analysis/{analysis_id}").get_json()
    assert detail["id"] == analysis_id
    assert detail["predictions"][0]["predicted_class"] == data["prediction"]
    assert detail["verification_results"]

    saved = client.post(f"/api/analysis/{analysis_id}/feedback",
                        json={"corrected_status": "REAL",
                              "comments": "Looks right", "helpful": True})
    assert saved.status_code == 201
    detail = client.get(f"/api/analysis/{analysis_id}").get_json()
    assert detail["feedback"][0]["corrected_status"] == "REAL"


def test_indexes_created_for_collections():
    database = fake_database()
    db = database._db
    assert ("created_at", {}) in db["analyses"].indexes
    assert any(key == "expires_at" and kw.get("expireAfterSeconds") == 0
               for key, kw in db["analyses"].indexes)
    for name in ("claims", "evidence", "predictions",
                 "verification_results", "deep_checks", "agent_logs",
                 "feedback"):
        keys = [key for key, _ in db[name].indexes]
        assert "analysis_id" in keys and "created_at" in keys
    assert "claim_id" in [k for k, _ in db["evidence"].indexes]
    assert "publication_date" in [k for k, _ in db["evidence"].indexes]


def test_privacy_full_text_not_stored_and_script_stripped():
    database = fake_database()
    result = {
        "prediction": "REAL", "verdict": "Real News",
        "verdict_status": "confident", "confidence": 0.9,
        "probabilities": {"real": 0.9, "fake": 0.1},
        "language": {"code": "pa", "name": "Punjabi"},
        "statistics": {"word_count": 50}, "model_name": "Logistic Regression",
    }
    analysis_id = database.save_analysis(
        input_type="text", headline=f"Title {REMOVED} here",
        text=f"secret body {REMOVED} text", result=result,
        evidence={"state": "not_searched", "claim": f"claim {REMOVED}",
                  "query_terms": [REMOVED, "budget"],
                  "trusted_matches": [], "factcheck_matches": []})
    assert analysis_id
    stored = str(database._db.collections)
    assert REMOVED not in stored
    assert "secret body" not in stored
    doc = database._db["analyses"].docs[0]
    assert "input_text" not in doc
    assert len(doc["input_hash"]) == 64
    assert doc["expires_at"] > doc["created_at"]


def test_validation_and_nosql_injection_rejected():
    database = fake_database()
    client = client_with(database)
    assert client.get("/api/analysis/not-an-id").status_code == 400
    assert client.get('/api/analysis/{"$gt":""}').status_code == 400
    assert client.post("/api/analysis/" + "b" * 24 + "/feedback",
                       json={"corrected_status": {"$ne": None}}
                       ).status_code == 400
    assert client.post("/api/analysis/" + "b" * 24 + "/feedback",
                       json={"corrected_status": "MAYBE"}).status_code == 400
    assert client.post("/api/analysis/" + "b" * 24 + "/feedback",
                       json={"corrected_status": "REAL",
                             "comments": "x" * 501}).status_code == 400
    assert client.get("/api/history?page=abc").status_code == 400
    assert client.get("/api/history?page=0").status_code == 400
    assert valid_id({"$gt": ""}) is None
    assert screen_safe(f"a {REMOVED} b") == "a b"


def test_pagination_bounds():
    database = fake_database()
    result = {
        "prediction": "FAKE", "verdict": "Fake News",
        "verdict_status": "confident", "confidence": 0.8,
        "probabilities": {"real": 0.2, "fake": 0.8},
        "language": {"code": "en", "name": "English"},
        "statistics": {"word_count": 40}, "model_name": "Logistic Regression",
    }
    for i in range(5):
        database.save_analysis(input_type="text", headline=f"Story {i}",
                               text=REAL_STYLE, result=result)
    page1 = database.history(page=1, page_size=2)
    page3 = database.history(page=3, page_size=2)
    assert page1["total"] == 5 and len(page1["items"]) == 2
    assert len(page3["items"]) == 1
    assert database.history(page=1, page_size=999)["page_size"] == 50


def test_deep_check_saved_with_agent_logs():
    database = fake_database()
    client = client_with(database)
    data = client.post("/api/predict",
                       json={"text": REAL_STYLE}).get_json()
    report = {
        "status": "UNVERIFIED", "explanation": "Not enough evidence.",
        "citations": [], "limitations": ["Agents only."],
        "model": "gemini/test",
        "agent_steps": [{"agent": "Claim Extraction Agent",
                         "summary": "One claim."}],
    }
    deep_id = database.save_deep_check(
        analysis_id=data["analysis_id"], report=report)
    assert deep_id
    detail = client.get(f"/api/analysis/{data['analysis_id']}").get_json()
    assert detail["deep_checks"][0]["overall_status"] == "UNVERIFIED"
    assert database._db["agent_logs"].docs[0]["agent_name"] == \
        "Claim Extraction Agent"


def test_languages_and_model_performance_endpoints():
    client = client_with(SignalLensDatabase(uri=""))
    languages = client.get("/api/languages").get_json()["languages"]
    assert [lang["code"] for lang in languages] == ["en", "ur", "pa"]
    assert all(lang["name"].isascii() for lang in languages)
    perf = client.get("/api/model-performance").get_json()
    assert perf["languages"] and "100%" in perf["note"]
