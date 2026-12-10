# RAG-Eval

A production-style RAG pipeline built layer by layer, from document ingestion to answer evaluation.
It runs on real-world finance 10-K PDF filings.

### Features

- **Chunking:** 3 strategies (fixed, sentence and semantic).
- **Indexing:** 5 indexes (FAISS flat, IVF and HNSW, BM25 and Qdrant).
- **Query transformation:** 4 query types (original, rewritten, multi-query and HyDE).
- **Retrieval:** Hybrid, with dense and BM25 search, and cross-encoder reranking.
- **Benchmark:** All setup combinations are evaluated and top ones are saved for later service (e.g. FastAPI).
- **Evaluation:** Retrieved chunks are scored on hit, precision, recall, MRR, nDCG and first relevant rank at chunk and doc level. Generated answers are scored on correctness, faithfulness and relevance.
- **Eval sets:** Synthetic questions from RAGAS and questions from FinanceBench.
- **Citations:** Answers cite their sources by file name and page.
- **Grounded answers:** The model replies "I do not know" when the context has no answer.
- **LLM layer:** Claude, Gemini, ChatGPT and a local Ollama model each handle a different task.

### Key results

- **RAGAS (synthetic questions generated for this project)**
  - Best setup: fixed chunks, FAISS HNSW + BM25, multi-query, reranking.
  - 102 eval questions (76 validation, 26 test) from 10 of the 100 filings.
  - Doc recall 0.68, answer correctness 0.39.
  - The right document was retrieved for most validation questions, but 15 of 26 test answers were "I do not know", which lowered correctness. See [Analysis](#results-and-analysis).
- **[FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) (questions from Patronus AI)**
  - Best setup: semantic chunks, FAISS IVF + BM25, original query, no reranking.
  - 60 eval questions (45 validation, 15 test): 58 from 26 of the 100 filings, and 2 unanswerable ones added for this project.
  - Doc recall 0.33, answer correctness 0.10.
  - Retrieval often picked another filing of the same company, which lowered recall, and 13 of 15 test answers were "I do not know", which lowered correctness.


## Architecture

<p align="center"><img src="docs/architecture.svg" alt="Architecture: build, eval dataset, benchmark and pipeline phases" width="820"></p>

## Setup and how to run

**Prerequisites:** Python 3.10, Docker for the Qdrant server, and Ollama for query transformation. API keys for
Anthropic, Gemini and OpenAI are needed for runs that call them.

1. **Create a virtual environment** at `~/pyenv`. The scripts activate it from there.

   ```bash
   python3.10 -m venv ~/pyenv
   source ~/pyenv/bin/activate
   ```

2. **Install the requirements** and the NLTK sentence splitter data:

   ```bash
   pip install -r requirements.txt
   python -m nltk.downloader punkt_tab
   ```

3. **Start Qdrant and Ollama:**

   ```bash
   docker run -d --name qdrant -p 6333:6333 -v "$(pwd)/qdrant:/qdrant/storage" qdrant/qdrant
   ollama pull llama3.1:8b
   ```

4. **Add the API keys** to a `.env` file at the repository root. The scripts load it on every run. `HF_TOKEN` is
   optional.

   ```bash
   export HF_TOKEN=...
   export ANTHROPIC_API_KEY=...
   export GEMINI_API_KEY=...
   export OPENAI_API_KEY=...
   ```

5. **Download the data.** Put the 10-K PDFs from
   [FinanceBench](https://github.com/patronus-ai/financebench/tree/main/pdfs) in `data/financebench-10k/`. Put the
   [FinanceBench questions](https://huggingface.co/datasets/PatronusAI/financebench) at
   `data/eval_dataset/financebench_merged.jsonl`.

6. **Run the scripts in this order.** Each script reads its own file in `config/`. A setting can be changed for one run
   by adding it after the script name.

   | Script | What it runs |
   |---|---|
   | `bash scripts/build.sh` | Ingestion, chunking, embedding and indexing |
   | `bash scripts/eval_dataset.sh` | The RAGAS eval set |
   | `bash scripts/eval_dataset_converter.sh` | The FinanceBench eval set |
   | `bash scripts/benchmark.sh` | Retrieval on the validation set, then answers on the test set |

   Before the benchmark, set the build manifest and the eval set metadata paths in `config/benchmark_config.yaml`.

**Paid calls:** The project never calls a paid API by accident. A paid model is called only when the run is started
with `ALLOW_PAID_API=1`. Generating the RAGAS eval set and the benchmark's answer step use paid models.

```bash
ALLOW_PAID_API=1 bash scripts/benchmark.sh
```

**Tests:** `python -m pytest tests`

## Tech stack

| Layer | Tools |
|---|---|
| **Core** | Python 3.10, LangChain, YAML config (PyYAML), Pydantic, NumPy, PyTorch, pytest |
| **Ingestion** | PDF parsing with LangChain's `PyPDFium2Loader` |
| **Chunking** | Fixed, sentence and semantic chunkers, NLTK for sentence splitting |
| **Embedding** | sentence-transformers (`all-MiniLM-L6-v2`) |
| **Indexing** | FAISS (flat, IVF, HNSW), BM25 (`rank-bm25`), Qdrant in Docker |
| **Eval sets** | RAGAS test set generation with Claude Sonnet and Haiku, FinanceBench questions |
| **Query transformation** | Rewritten, multi-query and HyDE, with Llama 3.1 8B on Ollama (local) |
| **Retrieval** | Hybrid (dense and BM25, fused with RRF), cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) |
| **Context** | LangChain's `LongContextReorder` |
| **Generation** | Gemini 3.5 Flash-Lite |
| **Evaluation** | Hit, precision, recall, MRR, nDCG and first relevant rank at chunk and doc level, GPT-4.1-mini as judge for answers |
| **LLM layer** | LiteLLM through LangChain's `ChatLiteLLM`, for Anthropic, OpenAI, Gemini and Ollama models |

**Abbreviations:**
NLTK: Natural Language Toolkit ·
FAISS: Facebook AI Similarity Search ·
IVF: inverted file index ·
HNSW: Hierarchical Navigable Small World ·
BM25: Best Matching 25 ·
HyDE: Hypothetical Document Embeddings ·
RRF: reciprocal rank fusion ·
MRR: mean reciprocal rank ·
nDCG: normalized discounted cumulative gain ·
RAGAS: Retrieval Augmented Generation Assessment ·
LLM: large language model

## Design decisions

**1. Hash-named caches and records:**
The build layers (ingestion, chunking, embedding and indexing) are slow, while eval dataset generation, query
transformation and answer generation are expensive. Each layer therefore caches its artifacts under a hash of its
settings and of the earlier layers it depends on. Unchanged settings load the artifacts from the cache, and a changed
setting recomputes only what depends on it. Replies from the query, answer and judge LLMs are also cached in SQLite,
keyed by the prompt and model settings, so that a repeated call is not paid for twice.
The build ends with a manifest of its settings and paths, and the eval dataset layer creates its own metadata. The
benchmark evaluates every setup in the manifest on the supplied eval dataset and saves the best ones. These saved
setups can then configure serving, such as a FastAPI service or an MCP server.

**2. A different LLM provider for each task:**
Each task uses a different provider: Claude for the eval questions, a local Llama model for query transformation,
Gemini for the answers and GPT-4.1-mini for judging. Because of this split, no model grades its own work. All
providers go through one LLM layer, which lets a task switch provider in the config.

**3. A cheaper model for the knowledge graph:**
RAGAS first builds a knowledge graph from the documents and then writes the questions from that graph. Building the
graph needs a lot of tokens, because whole documents and chunks are sent to the model for simple extraction. Claude
Haiku does this step, since it costs 20 times less per token than Claude Sonnet. Because the questions and
reference answers set the quality of the benchmark, Claude Sonnet writes them.
*Trade-off:* Two models must be configured for one step.

**4. A validation set and a test set:**
The eval questions are split by percentage into a validation set and a test set. The percentages are set in the
config, 75% and 25% in these runs, and a fixed seed gives the same split on every run. On the validation set, every
setup is ranked by its retrieval scores. On the test set, the best setups generate answers, which are then judged.
This way the final scores come from questions that were not used to choose the setup.
*Trade-off:* With a small test set, one question can move the final scores noticeably.

**5. Retrieval scored at chunk level and document level:**
Document level shows whether the right filing was retrieved, and chunk level shows whether the evidence itself was
retrieved. A chunk is relevant when it comes from the right filing and at least half of its words are in an evidence
passage. Every setup is scored on the same number of top chunks, with or without reranking, so that the setups can be
compared.
*Trade-off:* Matching by words can mark a chunk as not relevant when the evidence passage is much shorter than the
chunk.

**6. A schema for each layer:**
Each layer has a schema for its data, so that the data it passes on always has the same format. The eval samples have
one too. Synthetic questions are generated and then saved in that schema. Questions from other sources are converted so
that they all maintain the same schema.

## Evaluation methodology

The numbers and models below are the ones used for the results in this README. They are set in the files in `config/`.

**Eval sets:**
Two eval sets are used.
- *RAGAS:* RAGAS samples 10 documents with more than 500 tokens, using a fixed seed. Claude Haiku builds a knowledge
  graph from them. Claude Sonnet then writes 102 questions, each with a reference answer and its source passages. The
  questions are single-hop specific, multi-hop abstract and multi-hop specific, 34 of each.
- *FinanceBench:* 58 questions are about 26 of the project's 100 filings. Two unanswerable questions from other filings
  are added. Their reference answer is "I don't know".

Each set is split with a fixed seed. 75% is used for validation and 25% for test.

**Retrieval metrics:**
Each retrieval result is scored on its top k=5 chunks, with or without reranking. The scores are given at two levels:
- *Chunk level:* A chunk is relevant if it comes from a source document and at least half of its words are in a source
  passage.
- *Doc level:* A chunk is relevant if it comes from a source document.

The metrics at each level are:
- *Hit:* 1 if the top chunks have at least one relevant chunk, otherwise 0.
  - Chunk level: at least one chunk matches a source passage.
  - Doc level: at least one chunk is from a source document.
- *Precision:* the share of the top chunks that are relevant.
  - Chunk level: chunks that match a source passage.
  - Doc level: chunks from a source document.
- *Recall:* the share of what should be found that was found.
  - Chunk level: all the relevant chunks of the build.
  - Doc level: all the source documents of the question.
- *MRR:* 1 divided by the rank of the first relevant chunk. A miss scores 0.
  - Chunk level: the first chunk that matches a source passage.
  - Doc level: the first chunk from a source document.
- *nDCG:* higher when the relevant chunks are near the top.
  - Chunk level: the chunks that match a source passage.
  - Doc level: the chunks from a source document.
- *First relevant rank:* the position of the first relevant chunk. A miss counts as 0.
  - Chunk level: the first chunk that matches a source passage.
  - Doc level: the first chunk from a source document.

**Setup ranking:**
Setups are ranked on the validation set by chunk recall. Ties are broken by doc recall and then chunk MRR.

**Answer metrics:**
The judge scores each answer from 0 to 1. A reply from the judge that cannot be read scores 0. A score from an unreadable reply is left out.

*With a reference answer (benchmark):*
- *Correctness:* how well the answer matches the reference answer.
- *Faithfulness:* how much of the answer the context supports.
- *Relevance:* how well the answer addresses the question.

*Without a reference answer (serving, such as a FastAPI service):*
- *Faithfulness:* how much of the answer the context supports.
- *Relevance:* how well the answer addresses the question.



**Judge:**
GPT-4.1-mini is the judge. It comes from a different provider than the question writer (Claude) and the answer writer
(Gemini), so no model grades its own work. Every "I do not know" answer in these runs scored 0 on all three measures.

## Results and analysis

### Retrieval

The benchmark compares 432 setups:
- 3 chunk types with 3 overlaps give 9 chunk sets.
- Each chunk set has 6 indexes (FAISS flat, three IVF, HNSW and Qdrant). This gives 54 builds.
- Each build is searched with 4 query types, with and without reranking. This gives 432 setups.

Each setup was scored on its top 5 chunks, using the validation questions (75% of each eval set). The top setups are
below.

**RAGAS:**

| Chunk (overlap) | Index | Query | Reranking | Chunk hit | Chunk recall | Chunk MRR | Doc hit | Doc recall |
|---|---|---|---|---|---|---|---|---|
| fixed (32) | FAISS HNSW | multi | yes | 0.711 | 0.087 | 0.474 | 0.776 | 0.681 |
| fixed (32) | FAISS flat | multi | yes | 0.697 | 0.085 | 0.458 | 0.776 | 0.687 |
| fixed (32) | Qdrant | multi | yes | 0.697 | 0.085 | 0.458 | 0.776 | 0.687 |
| fixed (32) | FAISS IVF (8) | rewritten | yes | 0.671 | 0.084 | 0.471 | 0.737 | 0.620 |
| fixed (32) | FAISS IVF (16) | rewritten | yes | 0.671 | 0.084 | 0.471 | 0.737 | 0.620 |

All five use fixed chunks and reranking. The scores of the five are close.

**FinanceBench:**

| Chunk (overlap) | Index | Query | Reranking | Chunk hit | Chunk recall | Chunk MRR | Doc hit | Doc recall |
|---|---|---|---|---|---|---|---|---|
| semantic (64) | FAISS IVF (8) | original | no | 0.067 | 0.067 | 0.031 | 0.333 | 0.333 |
| semantic (64) | FAISS IVF (16) | original | no | 0.067 | 0.067 | 0.031 | 0.333 | 0.333 |
| fixed (64) | FAISS IVF (8) | HyDE | yes | 0.133 | 0.059 | 0.087 | 0.311 | 0.311 |
| fixed (64) | FAISS IVF (16) | HyDE | yes | 0.133 | 0.059 | 0.087 | 0.311 | 0.311 |
| fixed (64) | FAISS IVF (4) | HyDE | yes | 0.133 | 0.058 | 0.084 | 0.289 | 0.289 |

The scores are low for two reasons. Retrieval often picks another filing of the same company. Some source passages are
also too short to make any chunk relevant.

Each table below changes one setting. The other settings stay at the best setup of that eval set. All searches are
hybrid, with BM25 added to the index.

**Chunk type:**

| Chunk type | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall |
|---|---|---|---|---|
| Fixed | 0.087 | 0.681 | 0.024 | 0.333 |
| Sentence | 0.053 | 0.681 | 0.024 | 0.444 |
| Semantic | 0.045 | 0.649 | 0.067 | 0.333 |

No chunk type is best on both eval sets. Each chunk type has a different number of relevant chunks. Chunk recall is
therefore not directly comparable between them.

**Overlap:**

| Overlap | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall |
|---|---|---|---|---|
| 32 | 0.087 | 0.681 | 0.024 | 0.356 |
| 64 | 0.072 | 0.617 | 0.067 | 0.333 |
| 128 | 0.057 | 0.657 | 0.004 | 0.333 |

On RAGAS, chunk recall falls as the overlap grows. Overlap also changes the number of relevant chunks. The cause was
not measured.

**Index:**

| Index | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall |
|---|---|---|---|---|
| FAISS flat | 0.085 | 0.687 | 0.044 | 0.333 |
| FAISS HNSW | 0.087 | 0.681 | 0.044 | 0.333 |
| FAISS IVF (4) | 0.079 | 0.654 | 0.046 | 0.333 |
| FAISS IVF (8) | 0.083 | 0.668 | 0.067 | 0.333 |
| FAISS IVF (16) | 0.083 | 0.668 | 0.067 | 0.333 |
| Qdrant | 0.085 | 0.687 | 0.044 | 0.333 |

The index changes the scores less than the chunk type does. FAISS flat and Qdrant give the same scores.

**Query type:**

| Query type | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall |
|---|---|---|---|---|
| Original | 0.083 | 0.668 | 0.067 | 0.333 |
| Rewritten | 0.080 | 0.627 | 0.004 | 0.356 |
| Multi-query | 0.087 | 0.681 | 0.030 | 0.444 |
| HyDE | 0.080 | 0.666 | 0.029 | 0.267 |

Multi-query has the highest doc recall on both eval sets. It searches with several phrasings of the question and merges
the results.

**Reranking:**

| Reranking | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall |
|---|---|---|---|---|
| No | 0.064 | 0.615 | 0.067 | 0.333 |
| Yes | 0.087 | 0.681 | 0.051 | 0.356 |

Reranking raises both scores on RAGAS. The reranker reads the question and each chunk together, and moves the best
matches to the top. On FinanceBench the result is mixed.

### Generated answers

The best setup of each eval set answered its test questions (25% of the set).

| Eval set | I do not know | Correctness | Faithfulness | Relevance |
|---|---|---|---|---|
| RAGAS | 58% | 0.392 | 0.404 | 0.396 |
| FinanceBench | 87% | 0.100 | 0.133 | 0.133 |

Most answers are "I do not know", and each of these scored 0. The prompt asks for this reply when the context does not
contain the answer.

### Cost and time

**Build:** The build of 100 filings runs locally. It took about 30 minutes.

| Stage | Time | Disk |
|---|---|---|
| Ingestion | 38 s | 170 MB of PDFs, 121 MB of parsed text |
| Chunking, per chunk set | 23 s (fixed), 27 s (sentence), 2.2 min (semantic) | 808 MB |
| Embedding, per chunk set | 1.2 to 2.2 min | 885 MB |
| Indexing, per chunk set | under 65 s | 9.1 GB |

Semantic chunking is the slowest chunker, because it embeds every sentence.

**Answer runs:**

| Eval set | Generation | Judge | Mean latency per question |
|---|---|---|---|
| RAGAS | $0.020 | $0.063 | 1.9 s |
| FinanceBench | $0.032 | $0.104 | 1.3 s |

FinanceBench cost more. Its best setup has no reranking, so each answer reads 20 chunks instead of 5.

## Problems faced and fixes

**1. A large and slow embedding cache:**
*Problem:* The first embedding cache was much larger than the vectors it held and slow to load. Its vectors also came
back as float64 instead of float32.
*Cause:* The cache was JSON, which writes every number as text.
*Fix:* The vectors of each document are now saved in NumPy's binary `.npz` format, which keeps the float32 type.

**2. Tiny extra chunks:**
*Problem:* The chunkers made extra chunks, some only 1 token long.
*Cause:* The splitter started one more window after the last token, so the last tokens were chunked twice.
*Fix:* The splitter now stops at the last token.

**3. Thinking tokens missing from the cost:**
*Problem:* The cost of a Gemini model that thinks before it answers was too low.
*Cause:* Gemini reports thinking tokens apart from the answer tokens, although it bills them as output.
*Fix:* Costs are now computed with LiteLLM's price map, from the token counts of each call.

**4. Recall rewarded irrelevant chunks:**
*Problem:* Longer and irrelevant chunks raised the recall score.
*Cause:* Recall counted the passage words found in every retrieved chunk of the right documents.
*Fix:* It was replaced by chunk recall and document recall.

**5. One unfinished reply could fail the knowledge graph build:**
*Problem:* A single LLM reply that did not finish could stop the whole build.
*Cause:* The build did not save its progress or skip the affected part.
*Fix:* The build now saves after each step. It drops only the node with the unfinished reply.

**6. An old cached reply could be reused:**
*Problem:* After a setting changed, an old LLM reply could still be loaded.
*Cause:* LangChain's cache key leaves out `max_tokens` and the Ollama settings.
*Fix:* These settings are now added to the cache key.

## Known issues and limitations

- **Filings of the same company:** Retrieval often picks another filing of the same company.
- **Short source passages:** Some FinanceBench source passages are too short to make any chunk relevant.
- **Many "I do not know" answers:** Most test answers are "I do not know".
- **Small corpus:** The index holds 100 filings.
- **Synthetic questions:** The RAGAS questions were written by an LLM. They come from only 10 of the 100 filings.
- **Small test sets:** With few test questions, one question can move the final scores noticeably.
- **Judge:** The scores come from one LLM judge. They were not checked against human ratings.
- **Code changes:** The caches do not notice a change in the code. The saved files must then be deleted by hand.

## Future work

**Solutions to try for the known issues:**
- **Metadata filtering:** Search only the filings of the company and year named in the question.
- **Chunk relevance:** Judge relevance in another way, such as by page.
- **Chunk size:** Try smaller chunks.
- **Larger corpus and eval sets:** Add more filings and more questions.
- **Judge check:** Compare the judge scores with human ratings.

**What a production version would add:**
- **An API:** A FastAPI service that answers questions, with load tests for speed under many users.
- **Access control:** User login, and limits on which documents each user can search.
- **Monitoring:** Logs of live questions, answer times and costs.
- **Guardrails:** Checks on what goes into and comes out of the model.
- **Red-teaming:** Tests that try to make the pipeline leak data or follow injected instructions.
