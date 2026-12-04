# Production RAG Engineering Series (Notebooks 01–19)

A progressive, hands-on engineering series covering **Retrieval-Augmented Generation (RAG)** from foundational dense vector search through hybrid lexical-semantic retrieval, cross-encoder reranking, AST-aware code indexing, knowledge graphs, cyclic LangGraph agents, multi-surface guardrails, and automated RAGAS evaluation.

Built and tested end-to-end in **Google Colab** with **Google Drive** persistence, **Gemini (`gemini-3.5-flash-lite`)**, **HuggingFace (`BAAI/bge-small-en-v1.5`)**, **LangChain**, and **LangGraph**.

---

## Tech Stack

| Layer | Tools & Models |
| :--- | :--- |
| **LLM & Judge** | `gemini-3.5-flash-lite` (`langchain-google-genai`, OpenAI-compatible endpoint) |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (`langchain-huggingface`, `sentence-transformers`) |
| **Orchestration & Agents** | `LangChain`, `LangGraph` (`StateGraph`, conditional routing, bounded cycles) |
| **Retrieval & Reranking** | `InMemoryVectorStore`, `FAISS` / `Chroma`, `BM25Okapi` (`rank_bm25`), Reciprocal Rank Fusion (RRF), `FlashRank` (`ms-marco-MiniLM-L-12-v2`) |
| **Code & Graph Analysis** | Python `ast` module, `LLMGraphTransformer`, `NetworkX`, `pyvis` |
| **Evaluation** | `RAGAS` (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`) |

---

## Curriculum & Repository Roadmap

### Phase 1: Core RAG Foundations & Chunking (Notebooks 01–06)
* **01 — Naive RAG Pipeline:** End-to-end ingestion, embedding generation, cosine similarity search, and grounded prompt construction.
* **02 — Document Loaders & Parsing:** Extracting structured text and metadata from PDFs, Markdown, and web sources.
* **03 — Chunking Strategies:** Fixed-size vs. recursive character splitting, chunk size/overlap trade-offs, and boundary preservation.
* **04 — Semantic & Structure-Aware Chunking:** Splitting along semantic similarity shifts and document headings.
* **05 — Vector Stores & Metadata Filtering:** Indexing embeddings with metadata tags for pre-filtering and scoped retrieval.
* **06 — Prompt Engineering for Grounded Generation:** Strict context-only instructions, citation formatting, and abstention when context is missing.

### Phase 2: Retrieval Optimization & Reranking (Notebooks 07–13)
* **07 — Query Transformation (Multi-Query & Step-Back):** Expanding ambiguous user prompts into multiple retrieval perspectives.
* **08 — HyDE (Hypothetical Document Embeddings):** Generating hypothetical answers to bridge lexical gaps in dense embedding space.
* **09 — Parent-Document & Sentence-Window Retrieval:** Indexing fine-grained chunks for precision while returning surrounding parent context for synthesis.
* **10 — Hybrid Search (Dense + BM25 + RRF):** Combining semantic embeddings with `BM25Okapi` lexical scoring via Reciprocal Rank Fusion ($k=60$).
* **11 — Cross-Encoder Reranking:** Two-stage retrieval using `FlashRank` (`ms-marco-MiniLM-L-12-v2`) to jointly score query–passage pairs.
* **12 — Contextual Compression:** Filtering irrelevant sentences from retrieved chunks before passing context to the LLM.
* **13 — Conversational RAG & Memory:** History-aware query reformulation for multi-turn dialogue without context drift.

### Phase 3: Domain-Specific & Agentic RAG Architectures (Notebooks 14–18)
* **14 — Codebase RAG (`14_codebase_rag.ipynb`):**
  * Parses Python repositories via the built-in `ast` module into function/class-level units with line numbers and call metadata.
  * Combines Dense + BM25 + RRF retrieval with **1-hop static call-graph expansion** so callers and callees are retrieved alongside target functions.
* **15 — GraphRAG (`15_graphrag.ipynb`):**
  * Extracts ontology-constrained `(Subject, Predicate, Object)` triples using `LLMGraphTransformer`.
  * Builds a `NetworkX` knowledge graph for multi-hop entity traversal and renders interactive graph visualizations with `pyvis`.
* **16 — Agentic RAG with LangGraph (`16_agentic_rag_langgraph_crag.ipynb`):**
  * Implements **Corrective RAG (CRAG)** as a stateful `LangGraph` workflow (`retrieve` $\rightarrow$ `grade_documents` $\rightarrow$ `rewrite_query` $\rightarrow$ `generate`).
  * Filters decoy/irrelevant chunks and self-corrects failed retrievals within a strict `MAX_RETRIES = 2` loop bound.
* **17 — Guardrails: Hallucinations, Prompt Injection & Unsafe Outputs (`17_guardrails_hallucinations_prompt_injection.ipynb`):**
  * Secures all three attack surfaces—**Input**, **Context**, and **Output**—inside a 5-node `LangGraph` pipeline (`input_guard`, `retrieve`, `generate`, `groundedness_check`, `output_guard`).
  * Isolates untrusted retrieved documents against indirect prompt injection and benchmarks defense-in-depth on a 10-case red-team suite (9 attacks + 1 legitimate control).
* **18 — Production RAG Patterns & Latency/Cost Optimization:**
  * Caching, streaming responses, fallback routing, and end-to-end observability patterns.

### Phase 4: Automated RAG Evaluation (Notebook 19)
* **19 — Evaluating RAG with RAGAS (`19_evaluating_rag_with_ragas.ipynb`):**
  * Benchmarks **Pipeline 1 (Naive Vector)** vs. **Pipeline 2 (Hybrid + Rerank)** against a 100-document knowledge base and 15-question golden test set (`golden_set_nb19.json`).
  * Scores all four orthogonal RAGAS metrics (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`), exports per-question diagnostics (`ragas_per_question_nb19.csv`), and isolates how a single truncated chunk degrades `context_precision` (`0.833` $\rightarrow$ `1.000`).

---

## Quick Start (Google Colab)

1. **Open any notebook** in Google Colab and mount Google Drive (`from google.colab import drive; drive.mount('/content/drive')`).
2. **Add your API key** to Colab Secrets (left sidebar $\rightarrow$ **Secrets** icon):
   * Name: `GEMINI_API_KEY`
   * Enable **Notebook access**.
3. **Run cells sequentially** from top to bottom—each notebook creates its own isolated subfolder under `/content/drive/MyDrive/data/` (`nb14/`, `nb15/`, `nb16/`, `nb17/`, `nb19/`) so datasets, graphs, and evaluation CSVs persist cleanly across sessions.

---

## Key Architectural Takeaways

* **Retrieval & Generation Fail Independently:** High fluency does not guarantee faithfulness. Measuring `context_precision` and `context_recall` separately from `faithfulness` pinpoints whether errors originate in chunking/retrieval or LLM synthesis.
* **Hybrid + Rerank Beats Single-Signal Search:** Fusing lexical (`BM25`) and semantic (`BGE`) rankings via RRF followed by cross-encoder reranking consistently improves top-$k$ precision on noisy corpora.
* **Bounded Agentic Loops & Fail-Closed Guardrails:** Production LangGraph pipelines require explicit retry caps (`MAX_RETRIES`) to prevent infinite loops and multi-stage safety checks to stop both direct jailbreaks and indirect document-poisoning attacks.
