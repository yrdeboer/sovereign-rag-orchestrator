2026 may 21

<!-- markdown-toc start - Don't edit this section. Run M-x markdown-toc-refresh-toc -->
**Table of Contents**

- [Agentic RAG: Hybrid Retrieval, Auditing & Benchmarking architectural blueprint](#agentic-rag-hybrid-retrieval-auditing--benchmarking-architectural-blueprint)
  - [My 6-week research sabbatical](#my-6-week-research-sabbatical)
  - [What this repo is for](#what-this-repo-is-for)
  - [What this repo does not show](#what-this-repo-does-not-show)
  - [Sovereign orchestration layer](#sovereign-orchestration-layer)
- [Overview of repo files](#overview-of-repo-files)
- [Technical highlights and Core Components](#technical-highlights-and-core-components)
  - [Enterprise cloud integration (AzureOpenAI SDK)](#enterprise-cloud-integration-azureopenai-sdk)
  - [Stateful session management & "Tokenomics"](#stateful-session-management--tokenomics)
  - [Agentic tool calling and routing](#agentic-tool-calling-and-routing)
  - [Advanced hybrid RAG pipeline](#advanced-hybrid-rag-pipeline)
  - [Synthetic data and automated evaluation suite](#synthetic-data-and-automated-evaluation-suite)
    - [Synthetic dataset generation ](#synthetic-dataset-generation)
    - [Benchmarking](#benchmarking)
- [Step by step execution guide](#step-by-step-execution-guide)
  - [Environment initialisation](#environment-initialisation)
  - [Build FAISS and BM25 indices](#build-faiss-and-bm25-indices)
  - [Query the agent](#query-the-agent)
  - [Run benchmarks](#run-benchmarks)
  - [Tool calling failure](#tool-calling-failure)
  - [RAG Query formulation volatility](#rag-query-formulation-volatility)
- [Architectural Disclaimer & Production Roadmap](#architectural-disclaimer--production-roadmap)
  - [1. Data Ingestion & State Persistence via Serialization](#1-data-ingestion--state-persistence-via-serialization)
  - [2. Thread Safety during Parallel Execution](#2-thread-safety-during-parallel-execution)
  - [3. Fined-Grained Error Resolution & Custom Exceptions](#3-fined-grained-error-resolution--custom-exceptions)

<!-- markdown-toc end -->


# Agentic RAG: Hybrid Retrieval, Auditing & Benchmarking architectural blueprint

## My 6-week research sabbatical
In a six week research sabbatical I have dived into some AI engineering practices
and typed the code myself along the way.

The first weeks were devoted to studying the most famous AI publications:
- Dropout (2014)
- Layer Normalization (2016)
- Attention is all you Need (2020)
- Language Models are Few Shot Learners (2020)

After which, I dissected the GPT architecture the famous "Karpathy way".
I even implemented the LoRA fine-tuning of a GPT2 model myself. I'll put that in a separate
repo because I'm not happy with the training results yet.

## What this repo is for
To show that I have a thorough understanding,
because I implemented it all myself,
of the following concepts:

- Deploying and calling suitable models
- Appropriate prompt formulation
- Keeping track of token usage and cost
- Persistent session management, including appropriate chat history summarization
- Agentic workflow orchestration
- Tool-calling
- Automated self-correction
- Retrieval Augmented Generation (RAG):
  - Creating and querying a local FAISS index database
  - Creating and querying a local BM25 scorer
  - Reciprocal Rank Fusion (meaningfully merging FAISS and BM25 ranked docs)
  - Effective reranking using a cheap small language model (SLM)
- Benchmarking performance

## What this repo does not show
Although I made this framework do pretty well,
I have not taken the time to make this code hard enough for real production
(it is a study after all).
For example, it uses files on disk as "database" and the error handling
should be much more considerate. Ah, and no tests ... 

## Sovereign orchestration layer and
The repo contains the core of an agentic chat of a virtual nameless insurance company.
The chat bot may answer questions of customers specifically about the status
of their policies and the policy conditions.

The architecture is depicted in Figure 1 below. It is designed as a Sovereign Orchestration Layer. While it currently utilizes Azure OpenAI
for raw token inference , the core logic, stateful session management , hybrid retrieval fusion , and evaluation
guardrails  are strictly decoupled from the model provider. This design allows for a seamless future migration
to fully local, open-source models (like Llama-3 or Mistral) running on sovereign infrastructure, without
changing a single line of application logic.

<p align="center">

```mermaid
flowchart TD
%% Subgraph 1: Session & Context Management
%% Manages persistent sessions and initial system prompts
subgraph Sessie ["1. Session & Context Management"]
U["User Query & Session ID"] --> SM["PersistentSessionManager(Load Chat History)"]
SM --> CTX["Assemble Message History(Includes Insurance System Prompt)"]
end

%% Subgraph 2: Stateful Agent Loop
%% Core reasoning loop using Azure OpenAI chat model[cite: 1, 2]
subgraph AgentKern ["2. Stateful Agent Loop"]
    CTX --> AGENT["Azure OpenAI Chat Model<br/>(AZ_DEPL_NAME_CHAT)"]
    AGENT --> REASON["Generate 'Thought' & Action Plan"]
    REASON --> DEC_TOOL{"Tool Call<br/>Triggered?"}
end

%% Subgraph 3: Tool Routing
%% Directs tool calls to policy lookup or hybrid RAG search[cite: 1]
subgraph ToolRouting ["3. Tool Execution & Routing"]
    DEC_TOOL -->|get_policy_status| DB["db_search.get_policy_status<br/>(Check Policy Status)"]
    DEC_TOOL -->|search_policy_conditions| RAG_START["rag.search_policy_conditions<br/>(Search Policy Conditions)"]
    DB --> TOOL_OUT["Tool Result Message"]
end

%% Subgraph 4: Hybrid RAG Pipeline
%% Multi-stage retrieval combining dense vector search, BM25, RRF, and LLM re-ranking[cite: 2, 4, 5]
subgraph HybridRAG ["4. Hybrid RAG Pipeline (rag.py)"]
    RAG_START --> FAISS["Dense Vector Search<br/>(FAISS Index + Azure Embeddings)"]
    RAG_START --> BM25["Sparse Keyword Search<br/>(Custom Tokenizer + BM25 Scorer)"]
    FAISS --> RRF["Reciprocal Rank Fusion<br/>(RRF Score: k=60)"]
    BM25 --> RRF
    RRF -->|Top 10 Chunks| RERANK["LLM Re-ranker<br/>(AZ_DEPL_NAME_CHAT_RERANKER)"]
    RERANK -->|Top 3 Chunks| FORMAT["Format Context Text<br/>(Metadata: Source, Page Numbers)"]
    FORMAT --> TOOL_OUT
end

TOOL_OUT -->|Append observation to messages| AGENT

%% Subgraph 5: Internal Auditor & Verification Loop
%% Critical evaluation model verifying candidate answers against retrieved chunks[cite: 1, 2]
subgraph AuditLoop ["5. Internal Auditor & Validation (agent.py)"]
    DEC_TOOL -->|No: Candidate Response| AUDIT["Internal Auditor Model<br/>(AZ_DEPL_NAME_INT_AUDITOR)"]
    AUDIT -->|"Evaluate response against factual chunks"| JSON_EVAL{"JSON Evaluation<br/>(correction_needed / try_again)"}
    
    JSON_EVAL -->|try_again = True & can_retry| RETRY["Append Auditor Feedback<br/>(role: developer)"]
    JSON_EVAL -->|correction_needed = Yes| OVERWRITE["Replace response with<br/>corrected answer"]
    JSON_EVAL -->|No correction needed| PASS["Keep original response"]
end

RETRY -->|Retry Loop: Revise reasoning| AGENT

%% Subgraph 6: Memory Management & Output Persistence
%% Context window compression and persistent session storage[cite: 1, 2, 3]
subgraph OutputPersist ["6. Memory Management & Output"]
    OVERWRITE --> CHECK_HIST{"Message Count > 10?"}
    PASS --> CHECK_HIST
    CHECK_HIST -->|Yes| SUMM["utils.summarise_history<br/>(AZ_DEPL_NAME_CHAT_SUMMARISER)"]
    CHECK_HIST -->|No| SAVE["PersistentSessionManager.save_history<br/>(Persist Session to Pickle)"]
    SUMM --> SAVE
    SAVE --> FINAL_OUT["Final Validated Response to Client"]
end
```

  <br>
  <em align=center><b>Figure 1: </b>Architecture diagram showing the end-to-end agentic workflow, integrating persistent session management, tool routing, a hybrid RAG pipeline (combining FAISS dense vector search and BM25 keyword matching via Reciprocal Rank Fusion and LLM re-ranking) and a dedicated internal auditor model that validates factual alignment against retrieved policy context to trigger automated self-correction loops</em>
</p>


# Overview of repo files

| **Filename** | **Description** |
| --- | --- |
| `README.md` | System documentation and architecture blueprint. |
| `conda_export.yaml` | Exported Conda environment specification for strict local environment replication. | 
| `log_basic_config.py` | Centralized application-wide logging layout configuration. | 
| `cost_tracker_module.py` | Transactional token accounting layer tracking consumption profiles and inference metrics. | 
| `session_manager.py` | Persistent session persistence engine indexing chat histories by distinct UUIDs. | 
| `config.py` | Global configuration constants, routing paradigms, and model deployment configurations. | 
| `policy_conditions_pdf_to_faiss_index.py` | Ingestion pipeline converting PDF documents into persistent dense FAISS indices. | 
| `policy_conditions_to_bm25_scorer.py` | Lexical ingestion pipeline constructing local sparse BM25 lookup tables. | 
| `agent.py` | Stateful runtime loop managing agent workflows, tool execution, and internal auditing. | 
| `utils.py` | General helper functions, tokenizers, client initialization routines, and history summarizers. | 
| `db_search.py` | Mock interface representing relational database lookups for insurance validation tasks. | 
| `rag.py` | Multi-engine RAG execution layer orchestrating FAISS, BM25, RRF logic, and SLM-driven context condensation. | 
| `create_golden_questions_with_teacher.py` | Synthetic dataset generation engine leveraging a high-tier Teacher LLM to parse raw documentation. | 
| `evaluate_agent_with_llm_judge.py` | Automated evaluation framework tracking regression profiles against the synthetic golden standard. |

# Technical highlights and Core Components
## Enterprise cloud integration (AzureOpenAI SDK)
Choosing and calling a variaty of models. For example, using a larger model as the main chat engine, Teacher and Judge (GPT-5-chat),
but a smaller model for summarising history or reranking RAG results (gpt-40-mini).

Authentication is done via RBAC and logging in using Azure CLI.

## Stateful session management & "Tokenomics"
The `PersistenSessionManager` allows to maintain state across conversations using session IDs.

The `CostTracker` keeps a record of all calls, input/cache/output tokens and the cost of each call. It
also keeps a daily running cost (which I found very reassuring).

## Agentic tool calling and routing
The chat agent follows a sequential agent loop `Thought -> Action -> Observation`.
Its "final answer" is then audited, possibly redacted or a retry may be initiated (a self-correction mechanism).

## Advanced hybrid RAG pipeline
This pipeline consists of the following steps:

1. PDF policy conditions are ingested, chunked into overlapping pieces and tagged with metadata (like page number).
2. The chunks are vector indexed using FAISS for dense semantic vector retrieval.
3. Parallel the same chunks are ingested to construct a BM25 scorer to retrieve exact matches. 
4. Ranked results from FAISS and BM25 are unified using Reciprocal Rank Fusion.
5. The top-10 RFF candidates are passed through a small language model to obtain the best context chunks that **together** should answer the query best.

## Synthetic data and automated evaluation suite
I have implemented a closed-loop system to validate engineering changes in a programmatic way.

### Synthetic dataset generation 
A "high tier" teacher model was used to parse the raw data source of policy conditions and to generate
a variation of challenging questions with answers from it. This "Golden Questions" dataset is later used
for benchmarking.

### Benchmarking
The "Golden Questions" are asked to the agent and the response is critically and quantifiable measured against
the golden standard. 

# Step by step execution guide
## Environment initialisation
    $ conda env create -f conda_export.yaml
	$ conda activate rag-audit-env

## Build FAISS and BM25 indices
    python policy_conditions_pdf_to_faiss_index.py policy-conditions/*pdf
	python policy_conditions_to_bm25_scorer.py policy-conditions/*pdf
	
    $ ls -1tr policy-conditions/
    auto.pdf
    woon.pdf
    boot.pdf
    auto-faiss-index.pkl 
    boot-faiss-index.pkl
    woon-faiss-index.pkl
    auto-bm25-scorer.pkl
    boot-bm25-scorer.pkl
    woon-bm25-scorer.pkl
    auto-golden-questions.json
    boot-golden-questions.json
    woon-golden-questions.json
    
## Query the agent
This can be done like so:

    $ python agent.py "Stel, mijn woning met polisnummer POL-30 is tijdelijk onbewoond (120 dagen) en tijdens die periode breekt er door vorst een waterleiding, waardoor schade ontstaat aan mijn huurdersbelang \u00e9n aan mijn inboedel. Wordt deze gecombineerde schade volledig vergoed?" None

The agent is queried and the first thing it decides to do is to execute a RAG call.
The "top 10 indices" are the indices of the most pieces of the policy conditions corpus ranked most relevant first:

    [2026-05-21 16:29:04 +0200 agent.py INFO] Tool call: yes: search_policy_conditions with arguments: {'query': 'vorst schade waterleiding onbewoond huurdersbelang inboedel', 'product_type': 'woon'}
    [2026-05-21 16:29:04 +0200 rag.py INFO] Top 10 indices: [32 34 31 39 60 33 38 40 23 27] (FAISS)
    [2026-05-21 16:29:04 +0200 rag.py INFO] Top 10 indices: [39 34 31 42 32 40  2 38  1 59] (BM25)
    [2026-05-21 16:29:04 +0200 rag.py INFO] Top 10 indices: [34, 39, 32, 31, 40, 38, 60, 33, 42, 59] (RRF)

The top 10 chunks are sent to a smaller language model to decide which combination of 3 chunks for the best ten
would best fit the query:

    [2026-05-21 16:29:06 +0200 rag.py INFO] Final best chunk IDs from re-ranker: [34, 39, 32]

This is sent again to the agent which decides it has enough information to formulate a final answer.

    Nee, de gecombineerde schade aan jouw huurdersbelang en inboedel wordt in dit geval **niet volledig vergoed**.  
    Omdat de woning **120 dagen onbewoond** was, geldt volgens de polisvoorwaarden een **uitsluiting voor schade door vorst en de daaruit voortvloeiende waterschade**.  
    **Bron:** policy-conditions/woon.pdf, pagina 16–17 en 20 (Inboedelverzekering INB-RV-01-251, Voorwaarden Woonverzekering – december 2025).

## Run benchmarks
The benchmarking tool has as non-production-ready shorthand to enable/disable some of the features.
The T's and F's mean True of False in expressions like TFF or TTF.
I got the score above 4 with room for more improvement with proper domain expert input and time.


Observations and improvements:

## Tool calling failure
The gpt-5-chat model too often fails to call the tools via the internal tool calling interface, instead it formulates a JSON
query in the text content. The internal auditor is prompted to berate the assistant and urge it try again, this helps somewhat.

## RAG Query formulation volatility
I noticed that the agent may decide to use different search queries in its RAG tool calling even with the same question, which leads to volatility in
the benchmark scores. Knobs to play with to mitigate this are:
- Better prompting for better search queries
- More but smaller RAG chunks
- Repeated RAG calls to bootstrap towards a complete answer
- Human in the loop (questions are now synthetic and the Teacher/Judge may diverge)

# Architectural Disclaimer & Production Roadmap
This repository functions as an advanced proof-of-concept to validate algorithmic workflows and
orchestration patterns. To maintain a lightweight footprint with zero external infrastructure dependencies,
several architectural abstractions were intentionally chosen:

## 1. Data Ingestion & State Persistence via Serialization
* **Current State:** The framework relies on local `pickle` serialization and flat-file storage blocks for session state and vector indexes. 
* **Production Path:** In an enterprise environment, this disk-bound persistence layer would be refactored into a scalable state store (e.g., Redis) and a dedicated distributed vector database (e.g., pgvector, Qdrant, or Azure AI Search).

## 2. Thread Safety during Parallel Execution
* **Current State:** The benchmarking suite alters global configuration parameters at runtime to isolate parallel CLI tasks. 
* **Production Path:** For concurrent production scale, configuration states will be handled via decoupled execution contexts or localized environment matrices.

## 3. Fined-Grained Error Resolution & Custom Exceptions
* **Current State:** Exception handling uses broad catch-blocks designed for debugging and pipeline logging.
* **Production Path:** Production deployments would incorporate a hierarchy of localized, domain-specific exception boundaries (e.g., `PolicyNotFoundError`, `TokenLimitExceeded`) combined with structured JSON logging for downstream APM tools.
 
