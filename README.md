# DocuMind AI — Enterprise-Style PDF RAG Assistant

**DocuMind AI** is a document question-answering application that lets users upload a PDF and ask questions grounded in its content. It uses a **LangGraph-orchestrated RAG workflow**, **hybrid retrieval**, **FastAPI**, and **Streamlit**, with **LangSmith** for cloud tracing and evaluation.

The project focuses on more than a basic “chat with PDF” demo: it demonstrates query validation, retrieval quality checks, query rewriting, answer validation, fallback handling, API-based backend design, containerization, and an evaluation workflow.

> **Project status:** This README describes the architecture and implementation discussed for DocuMind AI. Add deployment URLs, screenshots, measured evaluation results, and any features that are still pending only after they are verified in the running project.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [How the RAG Workflow Works](#how-the-rag-workflow-works)
- [Technology Stack](#technology-stack)
- [Retrieval Design](#retrieval-design)
- [API Design](#api-design)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Run with Docker](#run-with-docker)
- [Observability and Evaluation](#observability-and-evaluation)
- [Guardrails and Reliability](#guardrails-and-reliability)
- [Design Decisions and Trade-offs](#design-decisions-and-trade-offs)
- [Testing](#testing)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Challenges and Lessons Learned](#challenges-and-lessons-learned)
- [Author](#author)

---

## Overview

DocuMind AI converts a PDF into a searchable knowledge source and answers user questions using retrieved document context.

The application separates responsibilities:

- **Streamlit** provides the user interface for PDF upload, question submission, chat history, and source display.
- **FastAPI** exposes the backend endpoints and manages document sessions.
- **LangGraph** controls the RAG workflow and its conditional routing.
- **Hybrid retrieval** combines semantic vector search with BM25 keyword search.
- **LangSmith** captures execution traces and supports dataset-based evaluation.
- **Docker** packages the application for a reproducible container environment.
- **Render** a cloud deployment 

The system is designed to answer from the uploaded document rather than freely guessing. When a query is invalid, relevant evidence cannot be found, or the generated answer fails validation, the workflow can route to a rejection or fallback response.

## Problem Statement

Traditional PDF reading becomes inefficient when users need to repeatedly locate facts across long documents. A simple vector-search chatbot can also return weak context, miss exact keyword matches, or generate unsupported answers.

DocuMind AI addresses these issues with:

1. A document ingestion pipeline that extracts and chunks PDF content.
2. Hybrid retrieval to combine semantic and lexical matching.
3. Retrieval grading to assess whether the retrieved context is useful.
4. Query rewriting when the retrieved evidence is insufficient.
5. Answer validation and fallback handling to reduce unsupported responses.
6. Trace-based observability and a repeatable evaluation workflow.
7. people use this application  

## Key Features

- **PDF question answering** — upload a PDF and ask questions about its content.
- **Hybrid RAG** — combines Chroma vector retrieval and BM25 keyword retrieval.
- **Reciprocal Rank Fusion (RRF)** — merges ranked results from the two retrievers.
- **Query validation** — checks whether a question is suitable for document question answering.
- **Query rewriting** — reformulates a query when retrieval does not produce useful evidence.
- **Document grading** — evaluates retrieved documents before answer generation.
- **Answer validation** — checks the generated response before returning it.
- **Fallback and rejection paths** — handles insufficient evidence and invalid queries.
- **Source-aware responses** — returns source information alongside the answer.
- **API/UI separation** — Streamlit communicates with a FastAPI backend.
- **LangSmith tracing** — records LangChain/LangGraph execution traces for debugging and observability.
- **Dataset-based evaluation** — supports repeatable experiments using a LangSmith evaluation dataset.
- **Docker support** — provides a containerized runtime path.
- **cloud support** - render deployment 

---

## Architecture

### System architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -->|HTTP requests| API[FastAPI]
    API --> ING[PDF ingestion]
    ING --> CH[Document chunks]
    CH --> VS[(Chroma vector store)]
    CH --> BM[BM25 index]
    API --> GRAPH[LangGraph RAG workflow]
    GRAPH --> RET[Hybrid retrieval]
    VS --> RET
    BM --> RET
    GRAPH --> OUT[Answer and sources]
    OUT --> API
    API --> UI
    GRAPH -. traces .-> LS[LangSmith]
    EVAL[Evaluation dataset] --> LS
```

### LangGraph workflow

The following graph represents the workflow used in the project:

```mermaid
flowchart TD
    START([START]) --> QC[query_check]
    QC -->|Valid query| HR[hybrid_retrieval]
    QC -->|Invalid query| RQ[reject_query]

    HR --> GD[grade_document]
    GD -->|Relevant documents| GA[generate_answer]
    GD -->|Insufficient evidence| QR[query_rewrite]
    QR --> HR

    GA --> VA[validate_answer]
    VA -->|Valid answer| FR[final_response]
    VA -->|Invalid or unsupported answer| FB[fallback_response]

    GD -. no usable evidence / fallback route .-> FB
    RQ --> END([END])
    FR --> END
    FB --> END
```

**Workflow summary:** validate the question → retrieve relevant context → grade the retrieved documents → rewrite and retrieve again when needed → generate an answer → validate it → return a final or fallback response.

The graph is intentionally explicit: each node has a focused responsibility, while conditional edges control the next step.

---

## How the RAG Workflow Works

### 1. PDF ingestion

1. The user uploads a PDF through Streamlit.
2. Streamlit sends the file to the FastAPI upload endpoint.
3. The backend validates the upload and processes the PDF.
4. `PyPDFLoader` extracts the document text.
5. The text is split into overlapping chunks.
6. The chunks are embedded and indexed for retrieval.
7. The backend creates a session identifier and keeps the ingestion result available for subsequent chat requests.

### 2. Query validation

The `query_check` node checks the incoming question and determines whether it is appropriate for the document-QA workflow. Invalid requests are routed to `reject_query`.

### 3. Hybrid retrieval

The `hybrid_retrieval` node searches both:

- Chroma vector search for semantic similarity.
- BM25 search for lexical or exact-term matching.

The ranked results are combined using Reciprocal Rank Fusion.

### 4. Document grading and query rewriting

The `grade_document` node assesses whether the retrieved documents contain useful evidence.

- If the context is relevant, the workflow proceeds to answer generation.
- If the context is insufficient, the workflow routes to `query_rewrite`.
- The rewritten query is sent through retrieval again.

### 5. Answer generation and validation

The `generate_answer` node creates an answer using the retrieved document context. The `validate_answer` node checks whether the response is acceptable.

- A valid response is sent to `final_response`.
- An invalid or unsupported response is sent to `fallback_response`.

### 6. Response delivery

FastAPI returns the answer and source information to Streamlit, where the result is displayed in the chat interface.

---

## Technology Stack

| Area | Technology | Responsibility |
|---|---|---|
| Language | Python | Backend and RAG implementation |
| Orchestration | LangGraph | Stateful workflow and conditional routing |
| LLM framework | LangChain | Model and retrieval integrations |
| LLM | Google Gemini | Query processing and answer generation |
| Embeddings | `models/gemini-embedding-001` | Document and query embeddings |
| Vector search | Chroma | Semantic retrieval |
| Keyword search | BM25 | Lexical retrieval |
| PDF processing | PyPDFLoader | PDF text extraction |
| Backend API | FastAPI | Upload and chat endpoints |
| Frontend | Streamlit | User interface |
| Observability | LangSmith | Tracing and experiment inspection |
| Evaluation | LangSmith evaluation | Dataset-based evaluation |
| Containerization | Docker | Reproducible application packaging |
| Deployment  | Render | Cloud |

---

## What Is Used in This Project?

This section explains **which technologies are used in DocuMind AI and why each one is part of the system**.

| Technology / Component | How it is used in DocuMind AI |
|---|---|
| **Python** | Main programming language used to build the backend, document-processing pipeline, and RAG workflow. |
| **LangGraph** | Orchestrates the RAG workflow as a graph of nodes and conditional edges. It controls query validation, retrieval, document grading, query rewriting, answer generation, validation, and fallback routing. |
| **LangChain** | Connects the language model, embedding model, document loaders, text splitters, and retrieval components used by the application. |
| **Google Gemini (LLM)** | Processes user questions and generates answers grounded in the retrieved PDF context. |
| **Google Gemini Embeddings** | Converts document chunks and user queries into vector representations for semantic retrieval. The configured embedding model is `models/gemini-embedding-001`. |
| **PyPDFLoader** | Loads PDF files and extracts their text so the content can be processed by the RAG pipeline. |
| **Text Splitter** | Splits extracted PDF text into smaller, overlapping chunks. The current baseline uses a chunk size of 800 and an overlap of 150. |
| **Chroma** | Stores document embeddings in an in-memory vector store and performs semantic similarity search. |
| **BM25** | Performs keyword-based retrieval to find passages containing important terms from the user's question. |
| **Reciprocal Rank Fusion (RRF)** | Combines the ranked results from Chroma and BM25 into a single hybrid result list. |
| **FastAPI** | Provides backend REST endpoints for PDF upload and question answering. It also manages the current in-memory document sessions. |
| **Streamlit** | Provides the user interface for uploading PDFs, asking questions, viewing answers, and inspecting source information. |
| **LangSmith** | Captures cloud traces of LangChain/LangGraph runs and helps inspect execution paths, latency, errors, and model usage where available. |
| **LangSmith Evaluation** | Runs experiments against an evaluation dataset to assess answer quality and compare changes to the RAG workflow. |
| **Docker** | Packages the application environment so it can be built and run in a container. |
| **Render** | Deploy on CLoud

### How These Components Work Together

1. **Streamlit** accepts the PDF and the user's question.
2. **FastAPI** receives the upload, validates it, and starts document ingestion.
3. **PyPDFLoader** extracts text from the PDF, and the text splitter creates overlapping chunks.
4. **Google Gemini Embeddings** creates embeddings for the chunks.
5. **Chroma** indexes the embeddings, while **BM25** builds the keyword retriever.
6. **LangGraph** runs the question-answering workflow and controls its conditional paths.
7. **LangChain** connects the model and retrieval integrations used by the workflow.
8. **Google Gemini** helps validate/rewrite queries and generate answers, according to the configured graph nodes.
9. **LangSmith** records traces and supports evaluation experiments.
10. **FastAPI** returns the answer and source information to **Streamlit**.
11. **Render** cloud 

### Why This Technology Combination?

- **LangGraph** is used because the workflow needs explicit decision-making and conditional routing, rather than one linear RAG chain.
- **Hybrid retrieval** is used because semantic search and keyword search can complement each other.
- **FastAPI + Streamlit** separates backend processing from the user interface.
- **LangSmith** provides tracing and evaluation capabilities without requiring a custom observability dashboard for the initial version.
- **Docker + Render(cloud)** provides a repeatable way to package the application.

## Retrieval Design

The project uses hybrid retrieval rather than relying on vector similarity alone.

| Component | Configuration / role |
|---|---|
| Chunk size | 800 characters |
| Chunk overlap | 150 characters |
| Vector database | Chroma |
| Keyword retriever | BM25 |
| Retrieval count | Top 4 results per retriever |
| Fusion | Reciprocal Rank Fusion |
| RRF constant | 60 |

**Why hybrid retrieval?**

- Semantic retrieval can find conceptually related passages even when the wording differs.
- BM25 can perform well for exact terms, names, identifiers, and domain-specific phrases.
- RRF combines the ranked lists without requiring their raw similarity scores to be directly comparable.

These are the project's current baseline settings, not universal optimal values. They should be tuned using the evaluation dataset and representative documents.

---

## API Design

The Streamlit frontend communicates with the backend through FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/upload_pdf` | Validate and ingest a PDF; create a document session |
| `POST` | `/chat` | Ask a question using an existing document session |

### Upload flow

The upload endpoint:

1. Receives and validates the PDF.
2. Creates a unique session ID.
3. Temporarily stores the uploaded file for ingestion.
4. Builds the document retrieval resources.
5. Removes the temporary uploaded file after processing.
6. Stores the ingestion result in the backend's in-memory session store.
7. Returns the session ID for subsequent chat requests.

### Chat flow

The chat endpoint receives a `session_id` and a `question`, checks that the session exists, invokes the LangGraph workflow, and returns the answer with source information.

> **Session note:** The current session store is in memory. Sessions are lost when the backend process restarts. This implementation intentionally avoids PostgreSQL and persistent document storage.

---

## Project Structure

The following is the intended high-level layout. Keep filenames aligned with the actual repository if your implementation differs.

```text
documind-ai/
│
├── backend/
│   ├── main.py              # FastAPI endpoints
│   └── llm.py               # LLM, retrieval and LangGraph logic
│
├── frontend/
│   └── app.py               # Streamlit interface
│        # Backend/API tests
│    # Optional architecture notes
│          # Environment variable template
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12
- A Google AI API key with access to the configured Gemini models
- A LangSmith API key for tracing and evaluation
- Git
- Docker (optional, for container execution)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/documind-ai.git
cd documind-ai
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```


### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add the required values. See [Environment Variables](#environment-variables).

### 5. Start the FastAPI backend

From the project root:

```bash
uvicorn backend.main:app --reload
```

The API documentation is available at:

```text
http://localhost:8000/docs
```

### 6. Start the Streamlit frontend

Open a second terminal, activate the same virtual environment, and run:

```bash
streamlit run frontend/app.py
```

Open the local URL printed by Streamlit in your browser.

---

## Environment Variables

Create `.env` locally. Do not commit this file.

```env
GOOGLE_API_KEY=your_google_api_key

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=DocuMind-AI
```

Depending on your LangSmith account and SDK configuration, you may also need to set the LangSmith endpoint. Use the endpoint specified in your LangSmith project settings.

For GitHub, commit a `.env.example` containing placeholder values, never real credentials.

---

## Run with Docker

Build the image from the directory containing your Dockerfile:

```bash
docker build -t documind-ai .
```

Run the container:

```bash
docker run --env-file .env -p 8000:8000 documind-ai
```

The command above assumes the Dockerfile starts the FastAPI service on port `8000`. If the Dockerfile starts a different process or exposes a different port, update the command to match it.

If the frontend is not started by the Dockerfile, run Streamlit separately or add a suitable multi-service deployment configuration.

---

## Observability and Evaluation

### LangSmith tracing

LangSmith is used to inspect LangChain and LangGraph execution traces. Traces help investigate:

- Which graph nodes were executed.
- Where time is spent during a request.
- Model and retrieval inputs/outputs.
- Errors and failed runs.
- Latency and token/cost information when provided by the model integration.

This makes debugging more systematic than relying only on terminal output.

### Evaluation workflow

The project has a LangSmith evaluation dataset named:

`documind_evaluation_dataset`

A baseline experiment was run with 8 examples. Treat that as an initial evaluation run, not proof of production-level accuracy.

A useful evaluation set should include:

- Questions whose answers are explicitly present in the PDF.
- Questions requiring information from more than one passage.
- Questions with similar wording but different meanings.
- Questions whose answers are not present in the document.
- Ambiguous or malformed questions.
- Cases where retrieval returns irrelevant context.

### Metrics to report

Only publish values after running and recording the experiment.

| Metric | What it measures |
|---|---|
| Answer correctness | Whether the response answers the question correctly |
| Faithfulness | Whether the response is supported by retrieved context |
| Context relevance | Whether retrieved passages are useful for the question |
| Retrieval quality | Whether relevant evidence appears in the retrieved results |
| Latency | End-to-end response time and, where possible, node-level time |
| Failure rate | How often requests fail or require fallback handling |
| Cost | Model usage cost where provider usage data is available |

Add a results table after you have measured the values:

| Experiment | Dataset size | Correctness | Faithfulness | Avg. latency |
|---|---:|---:|---:|---:|
| Baseline | 8 | TBD | TBD | TBD |
| Improved retrieval | TBD | TBD | TBD | TBD |

Do not fill `TBD` values with estimates.

---

## Cloud Deployment with Render

DocuMind AI can be deployed to **Render** so the FastAPI backend can run as a cloud-hosted web service instead of only running locally.

### Deployment approach

- Push the project to a GitHub repository.
- Create a **Web Service** in Render and connect the repository.
- Configure the build and start commands to match the project.
- Add required secrets and environment variables in Render's environment settings.
- Deploy and verify the health of the API and the Streamlit frontend.

Example backend commands (adjust the paths and commands to match the actual repository):

**Build command**

```bash
pip install -r requirements.txt
```

**Start command**

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

If Streamlit is deployed as a separate service, configure its start command and set its API URL to the public FastAPI service URL. If both processes are packaged in one container, make sure the container process manager starts and monitors both services correctly.

> **Deployment status:** These are deployment instructions, not a claim that a live Render service is already deployed. Add the public service URL after deployment and testing.

### Deployment considerations

- Configure API keys as Render environment variables; never commit `.env`.
- Use Render logs to inspect startup errors and runtime exceptions.
- Confirm that the service binds to `0.0.0.0` and uses Render's `$PORT`.
- The current in-memory session store is temporary. Sessions can be lost after restarts or redeployments, and separate service instances will not share session state.
- Confirm the available memory and request limits for the selected Render plan before uploading large PDFs.

---

## Guardrails, Logging, and Reliability

DocuMind AI uses guardrails at multiple stages of the RAG workflow. These checks reduce avoidable failures and unsupported answers; they do not guarantee that every answer is correct.

### Guardrails

| Guardrail | Where it applies | Purpose |
|---|---|---|
| PDF upload validation | FastAPI upload endpoint | Rejects files that do not meet the application's PDF validation rules. |
| Query validation | `query_check` node | Checks whether the incoming question is suitable for document question answering. |
| Retrieval grading | `grade_document` node | Checks whether retrieved passages provide useful evidence for the question. |
| Query rewriting | `query_rewrite` node | Rephrases the question when the initial retrieval does not find sufficient evidence. |
| Answer validation | `validate_answer` node | Checks the generated answer before it is returned. |
| Fallback response | `fallback_response` node | Returns a controlled response when the answer cannot be validated or evidence is insufficient. |
| Session validation | FastAPI chat endpoint | Checks that the requested document session exists before invoking the graph. |
| Secret management | Local and cloud configuration | Keeps API keys outside source control by using environment variables. |

### Application logging

Use Python's standard `logging` module to record useful application events. Recommended events include:

- PDF upload started, validated, completed, or failed.
- Document ingestion completed and the number of chunks created.
- Chat request received and graph execution completed.
- Retrieval and validation outcomes.
- API errors, model-provider errors, and retry exhaustion.
- Request duration and relevant workflow node durations.

For production-oriented logs, prefer structured fields such as:

- `request_id` — identifies one API request.
- `session_id` — correlates activity with a document session; avoid exposing sensitive identifiers unnecessarily.
- `node_name` — identifies the LangGraph node.
- `duration_ms` — records elapsed time.
- `status` — success, rejected, fallback, or error.

Do not log API keys, full environment variables, or entire uploaded documents. Avoid logging sensitive user questions or document text unless there is a clear, consented need.

### LangSmith observability

LangSmith is used to trace LangChain and LangGraph execution. It helps inspect the workflow and investigate behavior across individual runs.

| Observability area | What to inspect |
|---|---|
| **Tracing** | End-to-end execution path, node runs, model calls, and retrieval steps. |
| **Debugging** | Inputs and outputs of graph nodes, exceptions, failed runs, and unexpected routing. |
| **Latency** | Total run duration and time spent in individual nodes or model calls. |
| **Token usage** | Prompt, completion, and total tokens when the model integration reports usage metadata. |
| **Cost** | Estimated model-call cost when token usage and model pricing metadata are available. Verify the values against provider billing; not every integration reports cost automatically. |
| **Monitoring** | Review run volume, errors, latency trends, and trace patterns over time. Configure alerts or dashboards separately if required by the deployment. |
| **Evaluation** | Run datasets and experiments to measure answer quality and compare prompt, retrieval, or workflow changes. |

**Important distinction:** LangSmith tracing provides run-level observability. Token and cost visibility depend on model/provider usage metadata and supported pricing information. Production alerting, custom application metrics, and dashboards may require additional configuration; do not assume they are automatically enabled by tracing.

### Evaluation strategy

Use a versioned evaluation dataset with representative questions and expected answers or grading criteria. Evaluate changes to retrieval, prompts, and graph routing against the same dataset.

Recommended evaluation dimensions:

- **Correctness:** Does the answer correctly address the question?
- **Faithfulness:** Is the answer supported by the retrieved document context?
- **Context relevance:** Did retrieval return passages relevant to the question?
- **Answer relevance:** Does the response stay focused on the question?
- **Fallback behavior:** Does the system avoid inventing an answer when evidence is missing?
- **Operational performance:** What are the latency, token usage, and cost trends across runs?

Record the dataset version, experiment name, number of examples, evaluator configuration, and measured results. Compare experiments rather than relying on a single successful example.

### Operational checklist

- [ ] Verify LangSmith traces are arriving for deployed runs.
- [ ] Confirm model token usage is visible for the configured Gemini integration.
- [ ] Validate cost reporting against actual provider usage and pricing.
- [ ] Record end-to-end and node-level latency.
- [ ] Add structured application logs and request correlation IDs.
- [ ] Test invalid uploads, invalid questions, irrelevant retrieval, and unsupported-answer fallback.
- [ ] Run the evaluation dataset after meaningful RAG changes.
- [ ] Review Render service logs after deployment and after failures.
- [ ] Keep secrets out of Git and logs.

## Guardrails and Reliability

DocuMind AI uses workflow-level checks to reduce invalid or unsupported responses:

- **Input validation:** checks whether the query is suitable for the application.
- **Retrieval grading:** checks whether retrieved documents contain useful evidence.
- **Query rewriting:** retries retrieval with a revised query when the initial evidence is insufficient.
- **Answer validation:** checks the generated response before it is returned.
- **Fallback response:** provides a controlled response when the answer cannot be validated.
- **API validation:** validates upload and chat request data and checks whether a document session exists.

These checks improve reliability, but they do not guarantee that every generated answer is correct. Evaluation against representative documents remains necessary.

---

## Design Decisions and Trade-offs

### 1. LangGraph for explicit workflow control

The RAG pipeline has multiple decisions and conditional paths. LangGraph makes those paths explicit and easier to inspect, test, and evolve than a single long chain.

### 2. Hybrid retrieval instead of vector-only retrieval

Combining BM25 and vector search helps balance exact keyword matching with semantic similarity. RRF provides a simple way to merge ranked results.

### 3. In-memory document sessions

The current implementation keeps session-specific ingestion resources in memory and avoids PostgreSQL and persistent Chroma storage.

**Trade-off:** this keeps the architecture simpler, but sessions do not survive backend restarts and are not shared across multiple backend instances.

### 4. FastAPI and Streamlit separation

FastAPI owns backend processing and API contracts. Streamlit owns presentation and user interaction. This separation allows the backend to be tested independently from the UI.

### 5. LangSmith for observability and evaluation

Using LangSmith provides trace inspection and experiment comparison without building a complete tracing and evaluation dashboard from scratch.

---

## Testing

Run the tests from the project root:

```bash
pytest
```

Recommended test coverage:

- PDF upload validation (valid and invalid files).
- PDF ingestion and chunk creation.
- Hybrid retriever behavior.
- Query validation and rejection routing.
- Retrieval grading and query rewrite routing.
- Answer validation and fallback routing.
- Chat request with a valid session ID.
- Chat request with an unknown or expired session ID.
- API error handling.

Add the actual test files and CI workflow as they are implemented. Do not describe unimplemented tests as passing.

---

## Limitations

- In-memory sessions are cleared when the backend restarts.
- The current design is not intended for horizontally scaled multi-instance deployment without shared session state.
- Retrieval quality depends on PDF text extraction, chunking, embedding quality, and document content.
- Evaluation quality depends on the coverage and correctness of the evaluation dataset.
- LangSmith traces and model usage data depend on correct environment configuration and provider instrumentation.
- Docker packaging does not, by itself, mean the application is deployed to a cloud hosting provider.

---

## Roadmap

- [ ] Expand the evaluation dataset with more document types and difficult questions.
- [ ] Compare retrieval configurations using repeatable LangSmith experiments.
- [ ] Add automated regression tests for graph routing and API behavior.
- [ ] Add structured application logs with request/session correlation IDs.
- [ ] Add latency and failure-rate reporting across representative runs.
- [ ] Add CI checks for linting and tests.
- [ ] Document and verify a cloud deployment.
- [ ] Revisit session persistence if multi-instance or long-lived sessions become a requirement.

---

## Challenges and Lessons Learned

Use this section to document real engineering decisions as the project evolves. A useful format is:

| Symptom | Root cause | Fix | Lesson |
|---|---|---|---|
| Retrieval misses an exact term | Semantic search alone may not rank exact matches highly | Add BM25 and fuse ranked results | Retrieval strategies should match the query types |
| Retrieved passages do not answer the question | Top-ranked context may still be irrelevant | Grade retrieved documents and rewrite the query when appropriate | Retrieval needs a quality check, not just a similarity score |
| Session is unavailable after backend restart | Session data is stored in process memory | Re-upload and process the PDF; consider shared persistence only if requirements change | Storage choices define reliability and scaling behavior |
| Model request is rate-limited | Provider quota or request-rate limits | Add bounded retry/backoff and handle exhausted retries gracefully | External model APIs need resilient error handling |

Replace or extend these examples with the exact incidents, logs, and fixes observed during development.

---

## Portfolio Context

DocuMind AI is one of four planned flagship projects in the AI Engineer portfolio:

1. **DocuMind AI** — document intelligence and hybrid RAG.
2. **DeepResearch AI** — research workflows and evidence synthesis.
3. **DataMind AI** — data analysis and insight generation.
4. **FlowPilot AI** — agentic workflow automation.

Keep these as separate repositories so each project can have its own architecture, setup instructions, tests, evaluation evidence, and deployment story. The goal is to demonstrate distinct engineering capabilities rather than combine unrelated projects into one large repository.

---

## Author

**Sanjay**

AI Engineer | Generative AI | Agentic AI | Python

