# AI Contract Clause Finder

An assistant that finds, compares and summarizes contract clauses, detects potentially missing clauses, and gives preliminary risk indicators. Every answer cites the document and page it came from.

Course-end project of **GenAI Products 101**. The contracts are fictional. The output is a preliminary automated analysis, not legal advice.

## How it works

```
contracts (PDF, DOCX) → clean → chunks → local embeddings → ChromaDB
                                                              │
question → input guardrail → agent (GPT-5 Mini) → controlled MCP tools
                                     │
                              output guardrail → answer with citations
```

| Part | Technology |
|---|---|
| Analysis, answers and tool selection | Azure OpenAI GPT-5 Mini |
| Embeddings, on this computer | Sentence Transformers, all-MiniLM-L6-v2 |
| Vector database | ChromaDB, persistent |
| Services | FastAPI |
| Agent tools, resources and prompts | FastMCP, Model Context Protocol |

## Files

```
contract_clause_finder.ipynb   the five tasks, in order, with their validation
contract_server.py             FastAPI endpoints and MCP server
contracts/                     four fictional contracts
evaluation/                    security, quality, regression and final reports
docs/report.md                 project report
docs/screenshots/              evidence of each step
outputs/audit_log.jsonl        audit log of the tool calls
requirements.txt               pinned versions
.env.example                   template of the configuration, without secrets
```

## Setup (Windows, Python 3.11, VS Code)

1. Create and activate a virtual environment.
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```
2. Install the dependencies.
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Configure Azure OpenAI. In [Microsoft Foundry](https://ai.azure.com), deploy `gpt-5-mini` as *Global Standard*. Copy `.env.example` as `.env` and complete it:

   | Variable | Value |
   |---|---|
   | `AZURE_OPENAI_ENDPOINT` | Base address of the resource |
   | `AZURE_OPENAI_API_KEY` | Key of the resource |
   | `OPENAI_API_VERSION` | `2025-04-01-preview` |
   | `AZURE_OPENAI_DEPLOYMENT` | Name of the deployment, not of the model |
   | `MAX_USD` (optional) | Spending cap of the notebook. Default: 1.00 |

`.env` is excluded from git. Never commit it or show it in a screenshot.

## Run the notebook

Open `contract_clause_finder.ipynb`, select the `.venv` kernel and choose **Run All**. The first run downloads the embedding model (about 90 MB). Each task ends with a list of `PASS` or `FAIL` checks.

The model answers are saved in `cache/`, so running it again costs almost nothing. Delete that folder to generate new answers.

## Run the server

The notebook starts and stops the server by itself. To run it alone, after Task 2 has created the database:

```powershell
python contract_server.py
```

- API documentation: <http://127.0.0.1:8000/docs>
- MCP endpoint: `http://127.0.0.1:8000/mcp`

| Endpoint | Purpose |
|---|---|
| `GET /health` | Server status |
| `GET /contracts` | List of contracts |
| `POST /search` | Semantic search |
| `POST /classify` | Clause type of a text |
| `GET /clauses/{clause_type}` | Clause by its type |
| `GET /compare/{clause_type}` | Same clause in every contract |
| `GET /missing-clauses` | Potentially missing clauses |
| `GET /risks` | Preliminary risk indicators |
| `GET /summary-context/{document}` | Content to summarize a contract |

MCP also offers three resources (`contracts://documents`, `contracts://clause-catalog`, `contracts://documents/{name}`) and two prompts (`analyze_contract`, `compare_contract_clause`).

The server is read-only, never calls the language model, and listens only on the local computer. It has no user authentication, so it must not be exposed to a network as it is.

## Security

- **Input guardrail:** prompt injection, sensitive data and excessive length.
- **Controlled execution:** allowed list of tools, argument validation and audit log.
- **Output guardrail:** citations, figures, wording, leaks and legal disclaimer.

Results and limitations are in [docs/report.md](docs/report.md).
