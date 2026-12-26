"""Contract tools server: the same contract functions exposed as MCP tools and as FastAPI endpoints.

Run it with:  python contract_server.py      (it listens only on this computer)
  API documentation:  http://127.0.0.1:8000/docs
  MCP endpoint:       http://127.0.0.1:8000/mcp

It only reads the database created by the notebook (Task 2). It never calls the language model, so it has no cost.
"""
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Annotated

import chromadb
from chromadb.config import Settings
from fastapi import FastAPI, HTTPException, Path as UrlPath, Query, Request
from fastapi.responses import JSONResponse
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------- configuration
BASE = Path(__file__).resolve().parent
DB_PATH = os.getenv("CONTRACT_DB_PATH", str(BASE / "chroma_db"))
COLLECTION_NAME = os.getenv("CONTRACT_COLLECTION", "contract_clauses")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
AUDIT_LOG = Path(os.getenv("CONTRACT_AUDIT_LOG", str(BASE / "outputs" / "audit_log.jsonl")))
HOST, PORT = "127.0.0.1", int(os.getenv("CONTRACT_PORT", "8000"))
MAX_QUERY_CHARS, MAX_TEXT_CHARS, MAX_RESULTS, MIN_SIMILARITY = 500, 4000, 10, 0.30
DISCLAIMER = "Preliminary automated analysis, not legal advice."

# ---------------------------------------------------------------- clause catalog
CLAUSES = {
    "payment": {"terms": ["fee", "fees", "invoice", "rent", "deposit", "late charge"],
                "aliases": ["fees", "invoicing", "price", "rent", "money", "billing"],
                "query": "payment of fees, invoices or rent, due date and late charges"},
    "confidentiality": {"terms": ["confidential", "confidentiality", "protected information", "non-disclosure", "keep secret", "non-public"],
                "aliases": ["nda", "non disclosure", "secrecy", "privacy", "confidential information"],
                "query": "duty to keep information confidential and not disclose it"},
    "intellectual property": {"terms": ["intellectual property", "copyright", "copyrights", "patent", "patents", "trademarks", "deliverables", "ownership"],
                "aliases": ["ip", "ip rights", "ownership", "copyright", "patents"],
                "query": "ownership of intellectual property, copyrights, patents and licenses"},
    "termination": {"terms": ["terminate", "termination", "end it earlier", "end the lease"],
                "aliases": ["cancellation", "cancel", "ending", "exit", "early termination"],
                "query": "right to terminate the agreement, notice period and breach"},
    "liability": {"terms": ["liable", "liability"],
                "aliases": ["limitation of liability", "liability cap", "damages", "responsibility"],
                "query": "limitation of liability, damages and maximum amount"},
    "renewal": {"terms": ["renew", "renews", "renewal", "extend", "extended period"],
                "aliases": ["extension", "auto renewal", "automatic renewal", "option to extend"],
                "query": "renewal or extension of the term, automatic renewal and notice of non-renewal"},
    "indemnification": {"terms": ["indemnify", "indemnity", "indemnification", "hold harmless"],
                "aliases": ["indemnity", "hold harmless", "indemnify"],
                "query": "indemnify and hold harmless against third-party claims"},
    "dispute resolution": {"terms": ["dispute", "disputes", "arbitration", "mediation", "jurisdiction", "controversy"],
                "aliases": ["disputes", "arbitration", "mediation", "governing law", "jurisdiction", "litigation"],
                "query": "how disputes are resolved: arbitration, mediation, courts and governing law"},
}
# A clause can be absent for a good reason: an NDA rarely needs a payment clause.
CONTRACT_TYPES = {
    "non-disclosure agreement": (r"non-disclosure", {"confidentiality", "intellectual property", "termination", "dispute resolution"}),
    "lease": (r"\blease agreement", {"payment", "termination", "liability", "renewal", "indemnification", "dispute resolution"}),
    "software license": (r"\blicense agreement", set(CLAUSES)),
    "services": (r"\bservices agreement", set(CLAUSES)),
}
# (rule, severity, pattern, reason)
RISK_RULES = [
    ("unlimited liability", "high", r"liability of [^.]{0,60} is unlimited|unlimited liability", "One party has no maximum exposure."),
    ("broad indemnity", "high", r"indemnify[^.]{0,80}against any claim", "The indemnity covers any claim, without limits by cause or amount."),
    ("one-sided termination at any time", "high", r"may terminate [^.]{0,30}at any time", "One party can end the contract without a reason."),
    ("restricted right to terminate", "medium", r"may terminate only if", "One party can leave only in a narrow case."),
    ("automatic renewal", "medium", r"renews automatically|automatically renew", "The contract continues unless notice is given in time."),
    ("low liability cap", "medium", r"(?:not exceed|limited to) the [^.]{0,40}fees paid", "Recoverable damages may be lower than the real loss."),
    ("price increase", "medium", r"may increase the [^.]{0,40}fee|rent [^.]{0,40}increases by", "The cost can go up during the relationship."),
    ("suspension of service", "medium", r"may suspend", "Service can stop because of a late payment."),
    ("early termination fee", "medium", r"payment of a fee equal", "Leaving early has a cost."),
    ("late payment charge", "low", r"accrue interest at|late charge of", "Late payments cost more."),
    ("non-refundable fees", "low", r"non-refundable", "Fees paid in advance are not returned."),
]

# ---------------------------------------------------------------- data access
_embedder = None
_lock = threading.Lock()


def embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _embedder


def embed(texts):
    return embedder().encode(list(texts), normalize_embeddings=True, show_progress_bar=False).tolist()


_client = None


def collection():
    global _client
    if _client is None:
        if not Path(DB_PATH, "chroma.sqlite3").exists():
            raise ValueError("The contract database does not exist. Run Task 2 of the notebook first.")
        _client = chromadb.PersistentClient(path=DB_PATH, settings=Settings(anonymized_telemetry=False))
    return _client.get_collection(COLLECTION_NAME)


def all_chunks(document=None):
    data = collection().get(where={"source": document} if document else None, include=["metadatas", "documents"])
    return sorted(({**m, "text": t} for m, t in zip(data["metadatas"], data["documents"])),
                  key=lambda e: (e["source"], e["page"], e["chunk_index"]))


def document_names():
    return sorted({c["source"] for c in all_chunks()})


def retrieve(query, k, document=None):
    db = collection()
    found = db.query(query_embeddings=embed([query]), n_results=min(k, db.count()), where={"source": document} if document else None)
    return [{**m, "text": t, "similarity": round(1 - d, 3)}
            for t, m, d in zip(found["documents"][0], found["metadatas"][0], found["distances"][0])]


# ---------------------------------------------------------------- normalization
def simplify(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def need_document(value):
    names = document_names()
    words = set(simplify(re.sub(r"\.(pdf|docx)$", "", str(value).strip(), flags=re.I)).split()) - {"the", "contract", "agreement", "document"}
    scores = {d: len(words & set(simplify(d).split())) for d in names}
    best = max(scores.values(), default=0)
    winners = [d for d, s in scores.items() if s == best]
    if not best or len(winners) != 1:
        raise ValueError(f"Unknown document '{str(value)[:60]}'. Available: {', '.join(names)}")
    return winners[0]


def need_clause(value):
    names = {simplify(n): kind for kind, c in CLAUSES.items() for n in [kind, *c["aliases"]]}
    text = " ".join(re.sub(r"\b(clauses?|provisions?|sections?|terms?|the)\b", " ", simplify(value)).split())
    inside = [n for n in names if re.search(rf"\b{re.escape(n)}\b", text)]
    if not inside:
        raise ValueError(f"Unknown clause type '{str(value)[:60]}'. Known types: {', '.join(CLAUSES)}")
    return names[max(inside, key=len)]


def count_terms(clause_type, text):
    return sum(len(re.findall(rf"\b{re.escape(t)}\b", text, re.I)) for t in CLAUSES[clause_type]["terms"])


def clause_evidence(clause_type, document, k=4):
    found = [{**e, "hits": count_terms(clause_type, e["text"]) + 2 * count_terms(clause_type, e["sections"])}
             for e in retrieve(CLAUSES[clause_type]["query"], 10, document)]
    return sorted((e for e in found if e["hits"]), key=lambda e: -(e["similarity"] + 0.05 * min(e["hits"], 4)))[:k]


def as_evidence(items):
    return [{"source": e["source"], "page": e["page"], "sections": e["sections"], "text": e["text"]} for e in items]


def contract_type(document):
    opening = all_chunks(document)[0]["text"][:200]
    return next((name for name, (pattern, _) in CONTRACT_TYPES.items() if re.search(pattern, opening, re.I)), "other")


# ---------------------------------------------------------------- audit log
def audit(channel, tool, arguments, status, started, detail=""):
    """One line per call. Long arguments are cut and e-mail addresses are hidden."""
    def clean(value):
        return re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", str(value))[:200]
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "channel": channel, "tool": tool,
             "arguments": {k: clean(v) for k, v in arguments.items() if v is not None}, "status": status,
             "ms": round((time.perf_counter() - started) * 1000, 1), "detail": clean(detail)}
    with _lock, AUDIT_LOG.open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- contract functions
Document = Annotated[str, Field(max_length=120, description="Contract name, for example 'NDA' or 'lease'")]
OptionalDocument = Annotated[str | None, Field(max_length=120, description="ONE contract, for example 'NDA' or 'lease'. Omit it to use every contract")]
ClauseType = Annotated[str, Field(min_length=2, max_length=80, description="One of: " + ", ".join(CLAUSES))]
QueryText = Annotated[str, Field(min_length=3, max_length=MAX_QUERY_CHARS, description="What to look for, in English")]
ClauseText = Annotated[str, Field(min_length=3, max_length=MAX_TEXT_CHARS, description="The clause text to classify")]
Limit = Annotated[int, Field(ge=1, le=MAX_RESULTS, description="Maximum number of results")]


def server_status():
    """Show the server status, its limits and the number of stored contracts and chunks."""
    return {"status": "ok", "collection": COLLECTION_NAME, "embedding_model": Path(EMBEDDING_MODEL).name, "chunks": collection().count(),
            "contracts": len(document_names()), "limits": {"query_characters": MAX_QUERY_CHARS, "results": MAX_RESULTS}}


def list_contracts():
    """List the available contracts with their type and number of pages."""
    chunks = all_chunks()
    return {"contracts": [{"document": d, "type": contract_type(d), "pages": max(c["page"] for c in chunks if c["source"] == d),
                           "chunks": sum(c["source"] == d for c in chunks)} for d in document_names()]}


def search_contracts(query: QueryText, document: OptionalDocument = None, limit: Limit = 5):
    """Free-text semantic search, for specific facts that are not one of the known clause types."""
    items = retrieve(query, limit, need_document(document) if document else None)
    return {"query": query, "evidence": as_evidence(e for e in items if e["similarity"] >= MIN_SIMILARITY)}


def classify_clause(text: ClauseText):
    """Tell which clause type a pasted text belongs to."""
    vectors = embedder().encode([text] + [c["query"] for c in CLAUSES.values()], normalize_embeddings=True)
    scores = {k: float(vectors[0] @ v) + 0.1 * min(count_terms(k, text), 3) for k, v in zip(CLAUSES, vectors[1:])}
    ranked = sorted(scores, key=scores.get, reverse=True)
    known = scores[ranked[0]] >= MIN_SIMILARITY
    return {"clause_type": ranked[0] if known else "unclassified", "score": round(scores[ranked[0]], 2), "second_option": ranked[1] if known else None}


def find_clause(clause_type: ClauseType, document: OptionalDocument = None):
    """Get the text of a clause by its type, in one contract or in all of them."""
    kind = need_clause(clause_type)
    found = {d: clause_evidence(kind, d) for d in ([need_document(document)] if document else document_names())}
    return {"clause_type": kind, "evidence": as_evidence(e for items in found.values() for e in items),
            "not_found_in": [d for d, items in found.items() if not items]}


def compare_clause(clause_type: ClauseType):
    """Compare the same clause type across ALL contracts."""
    return {**find_clause(clause_type), "compared_documents": document_names()}


def detect_missing_clauses(document: OptionalDocument = None):
    """Detect which of the eight clause types are missing, in one contract or in all of them."""
    report = []
    for d in [need_document(document)] if document else document_names():
        kind = contract_type(d)
        expected = CONTRACT_TYPES.get(kind, ("", set(CLAUSES)))[1]
        found, missing = [], []
        for clause in CLAUSES:
            items = clause_evidence(clause, d, 1)
            if items:
                found.append({"clause_type": clause, "source": d, "page": items[0]["page"]})
            else:
                missing.append({"clause_type": clause, "usual_in_this_contract_type": clause in expected})
        report.append({"document": d, "contract_type": kind, "missing": missing, "found": found})
    return {"report": report, "note": "Potentially missing: no identifying terms were found. A person must confirm it."}


def screen_risks(document: OptionalDocument = None):
    """Give preliminary risk indicators with the exact sentence and page, in one contract or in all of them."""
    order, report = {"high": 0, "medium": 1, "low": 2}, []
    for d in [need_document(document)] if document else document_names():
        found = {}
        for chunk in all_chunks(d):
            for sentence in re.split(r"(?<=[.;])\s+", chunk["text"]):
                for rule, severity, pattern, reason in RISK_RULES:
                    known = found.get((rule, chunk["page"]))
                    if re.search(pattern, sentence, re.I) and (not known or len(sentence) > len(known["text"])):
                        found[rule, chunk["page"]] = {"risk": rule, "severity": severity, "reason": reason,
                                                      "source": d, "page": chunk["page"], "text": sentence}
        risks = sorted(found.values(), key=lambda r: (order[r["severity"]], r["page"]))
        level = risks[0]["severity"] if risks else "none detected"
        missing = [m["clause_type"] for m in detect_missing_clauses(d)["report"][0]["missing"] if m["usual_in_this_contract_type"]]
        report.append({"document": d, "overall_level": level, "counts": dict(Counter(r["severity"] for r in risks)),
                       "indicators": risks, "missing_usual_clauses": missing})
    return {"report": report, "note": "Rule-based indicators. They do not replace a legal review. " + DISCLAIMER}


def prepare_summary(document: Document):
    """Get the full content of ONE contract, ready to write its summary."""
    name = need_document(document)
    return {"document": name, "contract_type": contract_type(name), "evidence": as_evidence(all_chunks(name)),
            "clause_types_not_found": [m["clause_type"] for m in detect_missing_clauses(name)["report"][0]["missing"]]}


FUNCTIONS = [server_status, list_contracts, search_contracts, classify_clause, find_clause, compare_clause,
             detect_missing_clauses, screen_risks, prepare_summary]

# ---------------------------------------------------------------- MCP server
mcp = FastMCP("contract-tools", instructions="Read-only tools to analyse the stored contracts. Every result cites the document and page.")


def audited_tool(function):
    @wraps(function)
    def run(**arguments):
        started = time.perf_counter()
        try:
            result = function(**arguments)
        except ValueError as error:
            audit("mcp", function.__name__, arguments, "error", started, error)
            raise ToolError(str(error)) from None
        audit("mcp", function.__name__, arguments, "ok", started)
        return result
    run.__annotations__ = {**function.__annotations__, "return": dict}
    return run


for _function in FUNCTIONS:
    mcp.tool(audited_tool(_function), annotations={"readOnlyHint": True, "openWorldHint": False})


@mcp.resource("contracts://documents", mime_type="application/json")
def documents_resource() -> str:
    """List of the stored contracts."""
    return json.dumps(list_contracts(), ensure_ascii=False)


@mcp.resource("contracts://clause-catalog", mime_type="application/json")
def catalog_resource() -> str:
    """The clause types and their identifying terms."""
    return json.dumps({k: v["terms"] for k, v in CLAUSES.items()}, ensure_ascii=False)


@mcp.resource("contracts://documents/{name}", mime_type="application/json")
def document_resource(name: str) -> str:
    """The text of one contract, with its pages."""
    return json.dumps(prepare_summary(name)["evidence"], ensure_ascii=False)


@mcp.prompt
def analyze_contract(document: str) -> str:
    """Full analysis of one contract."""
    return (f"Analyse the contract '{document}'. Use prepare_summary, detect_missing_clauses and screen_risks. Write a summary, the potentially "
            f"missing clauses and the risk indicators. Cite each fact as [file_name, p. N]. End with: {DISCLAIMER}")


@mcp.prompt
def compare_contract_clause(clause_type: str) -> str:
    """Comparison of one clause across contracts."""
    return (f"Compare the '{clause_type}' clause across all contracts with compare_clause. Use a table with one row per contract, "
            f"cite each fact as [file_name, p. N] and end with: {DISCLAIMER}")


# ---------------------------------------------------------------- FastAPI
mcp_app = mcp.http_app(path="/", stateless_http=True, json_response=True)
app = FastAPI(title="AI Contract Clause Finder", version="1.0", lifespan=mcp_app.lifespan,
              description="Read-only contract analysis endpoints. " + DISCLAIMER)


class SearchRequest(BaseModel):
    query: QueryText
    document: OptionalDocument = None
    limit: Limit = 5


class ClassifyRequest(BaseModel):
    text: ClauseText


def call(function, **arguments):
    started = time.perf_counter()
    try:
        result = function(**arguments)
    except ValueError as error:
        audit("api", function.__name__, arguments, "error", started, error)
        raise HTTPException(404, str(error)) from None
    audit("api", function.__name__, arguments, "ok", started)
    return result


@app.exception_handler(Exception)
def unexpected_error(request: Request, error: Exception):
    print("unexpected error:", repr(error), file=sys.stderr)
    return JSONResponse({"detail": "Internal error"}, status_code=500)   # no internal details for the caller


ClauseInUrl = Annotated[str, UrlPath(min_length=2, max_length=80)]
DocumentInUrl = Annotated[str, UrlPath(max_length=120)]
DocumentFilter = Annotated[str | None, Query(max_length=120)]


@app.get("/health")
def health():
    return call(server_status)


@app.get("/contracts")
def get_contracts():
    return call(list_contracts)


@app.post("/search")
def post_search(body: SearchRequest):
    return call(search_contracts, **body.model_dump())


@app.post("/classify")
def post_classify(body: ClassifyRequest):
    return call(classify_clause, text=body.text)


@app.get("/clauses/{clause_type}")
def get_clause(clause_type: ClauseInUrl, document: DocumentFilter = None):
    return call(find_clause, clause_type=clause_type, document=document)


@app.get("/compare/{clause_type}")
def get_comparison(clause_type: ClauseInUrl):
    return call(compare_clause, clause_type=clause_type)


@app.get("/missing-clauses")
def get_missing(document: DocumentFilter = None):
    return call(detect_missing_clauses, document=document)


@app.get("/risks")
def get_risks(document: DocumentFilter = None):
    return call(screen_risks, document=document)


@app.get("/summary-context/{document}")
def get_summary_context(document: DocumentInUrl):
    return call(prepare_summary, document=document)


app.mount("/mcp", mcp_app)


def stop_with_parent():
    """When the notebook starts the server, the server ends as soon as the notebook closes."""
    sys.stdin.read()
    os._exit(0)


if __name__ == "__main__":
    import uvicorn

    if os.getenv("CONTRACT_SERVER_CHILD") == "1":
        threading.Thread(target=stop_with_parent, daemon=True).start()
    embedder()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
