---
title: FinBase Policy Assistant
emoji: 📚
colorFrom: green
colorTo: blue
sdk: static
---

# FinBase policy assistant

Ask a question about the six sample FinBase handbooks, expand the evidence, then open the original PDF at the cited page. The sample policies describe a fictional service. No account access or transaction processing is available.

## Public browser demo

The static build uses browser-side Transformers.js, MiniLM query embeddings and exact dot products against the same saved vectors. SmolLM2-135M-Instruct selects a passage sentence. The first visit downloads model files (roughly 170 MB). The app labels its fallback when only keyword search or vector search is ready. The OpenAPI endpoints, Qwen and evaluation figures below refer to the Python application only. All six sample PDFs are at the project root.

## Start locally

Use Python 3.11 and a C++ build toolchain for llama-cpp-python, or use Docker. Run commands from this directory.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux instead: source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 7860
```

Open http://localhost:7860 and try “What happens if a UPI payment fails after money is debited?” Expand the answer to check page 2 of sample_2.pdf. Try “Does FinBase offer a 30-year home loan?” to see an abstention.

Docker alternative (also suitable for a Docker Space on CPU):

```bash
docker build -t finbase .
docker run --rm -p 7860:7860 finbase
```

The Docker build downloads both models. For a local Python run, the encoder downloads on startup and the language model on the first supported request. Allow about 1.2 GB for model weights plus dependencies. No API key is required. Optional environment variables:

| Variable | Purpose |
|---|---|
| MODEL_PATH | Path to a compatible local Qwen GGUF instead of downloading it |
| HF_HOME | Hugging Face cache directory |
| HF_HUB_OFFLINE | Set to 1 only once both models are cached |
| OMP_NUM_THREADS | CPU parallelism for native libraries |

## Architecture

```mermaid
flowchart LR
  PDFs[Six PDFs] --> P[pdfplumber]
  P --> C[Section and table chunks]
  C --> M[MiniLM]
  M --> V[Normalized vectors]
  V --> F[FAISS]
  U[Browser] --> A[FastAPI]
  A --> Q[Question plus optional previous turn]
  Q --> M2[MiniLM query]
  M2 --> F
  F --> R[Lexical and policy reranking]
  R --> G{Evidence sufficient?}
  G -->|No| X[Abstain]
  G -->|Yes| L[Qwen span selection]
  L --> S[Validate selection and attach source]
  S --> U
  X --> U
```

### Building the index

The included corpus and vectors allow fast startup. To regenerate after a document change:

```bash
python ingest.py
python indexing.py
```

Restart the service after rebuilding. Recheck evaluation IDs if passage order changes.

- The parser skips contents pages, tracks headings across pages and keeps each citation on one page. It groups prose at sentence boundaries and retains headers with up to six table rows. A font substitution in these PDFs produces an isolated n before currency digits, which is normalized to ₹. This rule is specific to these documents.
- Each of 1,031 passages has a filename, page, heading and product. The corpus is ordered by document and page. Page breaks may split a condition. Very long paragraphs may be truncated by the encoder.
- Sentence Transformers all-MiniLM-L6-v2 produces normalized 384-dimensional vectors. FAISS IndexFlatIP performs exact cosine search on this small corpus. Loading saved vectors avoids re-embedding at request time.
- The score combines 59% cosine similarity and 41% query-term coverage with small adjustments for product tables and primary clauses. Repeated FAQ headings are collapsed. A minimum cosine of 0.26, lexical overlap and a combined score of at least 0.45 filter weak results. These are development heuristics, not probabilities.
- Example conflict: the personal loan FAQ cites 4.2 for foreclosure. The primary text puts processing charges in 4.2 and foreclosure in 6.2 on page 3. Primary sections receive priority. This heuristic does not resolve every contradiction.

### Answer generation

The top passage goes to Qwen2.5-Coder-1.5B-Instruct, quantized Q4_K_M for CPU use. The prompt asks for the best matching span or zero. A grammar constrains output to valid IDs. The server returns the selected policy wording and adds page metadata itself. It keeps whole tables and related conditions together. This extractive design reduces invented numbers but sometimes returns more detail than needed. The model generates a selection, not a free-form explanation.

Term overlap reranks spans and can override a weak choice. An abstention can fall back to the best span if at least two query terms and half of the query vocabulary match. This can still produce a related but incomplete answer. Only one source is used per answer. The browser sends one previous supported question for simple follow-ups. A 64-entry in-memory response cache is shared across requests. Use only sample questions, never customer secrets. Production use would require privacy controls, rate limits, monitoring and stronger unsupported-query detection.

## API

Interactive schema at /docs, OpenAPI at /openapi.json. GET /health returns document and passage counts. GET /policy/sample_5.pdf returns a handbook. POST /ask accepts JSON:

```json
{"question":"What about after 25 months?","previous":"What is the personal loan foreclosure charge at 18 months?"}
```

The response contains answer and source. Source is null for an abstention, otherwise it contains file, topic, section, page and text. Each input is limited to 350 characters. Invalid or empty questions return HTTP 422.

## Reproduce the checks

```bash
python -m unittest -v test_api
python evaluate.py
```

The API suite checks validation, PDF access, the homepage, unsupported questions and follow-up context. The benchmark uses one manually chosen passage per supported question and a short list of required facts. Hit@3 checks if that passage is among the first three results. Citation accuracy requires the exact passage. Grounding checks whether the displayed text is present in that source. A pass requires both citation and expected fragments, or a null source for an unsupported question. These checks cannot measure completeness or every acceptable alternative. Timing includes a retrieval diagnostic and the actual request, with a cold model load on the first supported case.

See [results.json](results.json) for each question, ranked IDs, response and timing. [baseline.json](baseline.json) captures the original 25-question run before sentence reranking and condition preservation. Eight extra questions were set aside to test generalization.


### Measured results

| Run | Expected passage in top 3 | Exact citation on supported cases | Correct abstentions | Overall checks |
|---|---:|---:|---:|---:|
| First 25 questions before tuning | 21/21 | 18/21 | 4/4 | 16/25 |
| Same 25 after tuning | 21/21 | 21/21 | 4/4 | 25/25 |
| Eight additional questions on first exposure | 6/6 | 4/6 | 2/2 | 6/8 |

The last two rows are preserved in [first_run.json](first_run.json). All 26 answers with a source were literal extracts. One extract still answered the wrong question. A request about opening a deposit returned withdrawal rules, and the model declined a question about a PAN photocopy. These failures motivated deposit intent expansion and plural normalization. Subsequent tests on those questions are regression checks, no longer independent evidence of generalization.


The combined regression log records 33/33 passing checks. The eight additional questions were rerun separately after the two fixes. Top-three IDs describe the raw retrieval diagnostic before any question rewriting.
