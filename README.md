# RAG-Eval

A production-style RAG pipeline built layer by layer, from document ingestion to answer evaluation.
It runs on a Jeep Gladiator 2023 owner's manual (one PDF, 418 pages) and on real-world finance 10-K PDF filings.

### Features

- **Chunking:** 3 strategies (fixed, sentence and semantic).
- **Indexing:** 5 indexes (FAISS flat, IVF and HNSW, BM25 and Qdrant).
- **Query transformation:** 4 query types (original, rewritten, multi-query and HyDE).
- **Retrieval:** Hybrid, with dense and BM25 search, and cross-encoder reranking.
- **Benchmark:** All setup combinations are evaluated and ranked, each is tested for a tie with the best (paired bootstrap with Holm correction), and the top ones are saved for later service (e.g. FastAPI).
- **Evaluation:** Retrieved chunks are scored on hit, precision, MRR, nDCG and first relevant rank at chunk and doc level, plus passage recall and doc recall. Generated answers are scored on correctness, faithfulness and relevance.
- **Eval sets:** Synthetic questions from RAGAS on the Jeep Gladiator manual, synthetic questions from RAGAS on the 10-K filings, and questions from FinanceBench.
- **Citations:** Answers cite their sources by file name and page.
- **Grounded answers:** The model replies "I do not know" when the context has no answer.
- **LLM layer:** Claude, Gemini, ChatGPT and a local Ollama model each handle a different task.
- **Tune:** One command runs the build, the eval dataset step and the benchmark, passing each step's paths to the next.
- **Ask:** One question in, answer with citations out, from a best setup of the benchmark.

### Key results

- **Jeep Gladiator 2023 manual (synthetic RAGAS questions generated for this project)**
  - Best setup: fixed chunks, FAISS flat + BM25, HyDE, no reranking.
  - 100 eval questions (75 validation, 25 test) from 1 manual of 418 pages.
  - Doc recall 1.00, answer correctness 0.97.
  - 0 of 25 test answers were "I do not know". See [Analysis](#results-and-analysis).
- **RAGAS (synthetic questions generated for this project)**
  - Best setup: fixed chunks, FAISS HNSW + BM25, multi-query, reranking.
  - 102 eval questions (76 validation, 26 test) from 10 of the 100 filings.
  - Doc recall 0.66, answer correctness 0.54.
  - The right document was retrieved for most validation questions, and 10 of 26 test answers were "I do not know", which lowered correctness. See [Analysis](#results-and-analysis).
- **[FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) (questions from Patronus AI)**
  - Best setup: fixed chunks, FAISS IVF + BM25, HyDE, no reranking.
  - 60 eval questions (45 validation, 15 test): 58 from 26 of the 100 filings, and 2 unanswerable ones added for this project.
  - Doc recall 0.38, answer correctness 0.13.
  - 13 of 15 test answers were "I do not know", which lowered correctness. See [Analysis](#results-and-analysis).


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
   | `bash scripts/tune.sh` | The build, the RAGAS eval set and the benchmark in one run, with the paths passed between steps |

   Before the benchmark, set the build manifest and the eval set metadata paths in `config/benchmark_config.yaml`.
   `tune.sh` does this itself.

7. **Ask a question.** Set `setup_path` in `config/ask_config.yaml` to a best setup file from the benchmark, then:

   ```bash
   ALLOW_PAID_API=1 bash scripts/ask.sh --question "How do I check the engine oil level?"
   ```

   With `run_answer_eval: true` (or `--answer_eval.run_answer_eval true`), the answer is also judged on faithfulness
   and relevance, with paid judge calls. Each question gets its own log, `log/ask_log_<YYYY-MM-DD_HHMMSS>.txt`.

**Paid calls:** The project never calls a paid API by accident. A paid model is called only when the run is started
with `ALLOW_PAID_API=1`. Generating the RAGAS eval set and the benchmark's answer step use paid models, so tune's eval
dataset and answer steps do too. Ask's answer step is paid.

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

**5. Evaluation metrics:**
Finding the right document does not mean finding the right text in it, so retrieval is scored in three ways. Every
setup is scored on its top 5 chunks (a config setting), so that setups can be compared.

**Document level: did we get the right document?** A chunk counts as relevant if it comes from the right document.

**Chunk level: did we get the right chunk texts?** A chunk counts as relevant if it comes from the right document and
its text matches a source passage by word pairs: it holds at least half of the passage, or at least half of it is in
the passage (chunks with at least 20 word pairs).

**Passage recall: how much of the source text did we get?** The share of source passages that the top chunk texts
cover together, where covered means at least half of a passage's word pairs.

Setups are ranked on passage recall, because it measures how much of the source text the top chunks retrieved, and
it divides by the number of source passages, which is the same for every setup. This makes setups with different
chunk types and overlaps comparable. Chunk recall divides by the number of relevant chunks in the build, which
changes with the chunking, so each setup would be measured against a different total. Document recall only shows
whether the right document was found, not whether the right text in it was retrieved.

Ties in passage recall are broken by chunk nDCG, then document hit. A paired bootstrap with the Holm correction shows
which setups are tied with the best, because a small gap can be chance.

*Trade-off:* Matching by word pairs can miss a chunk that says the same thing in other words.

**6. Setups are chosen on retrieval scores:**
The benchmark builds many setups, and generating and judging answers for each of them would cost too much. Setups are
therefore ranked on their retrieval scores on the validation set, and only the best ones generate answers on the test
set.
*Trade-off:* A setup that ranks lower on retrieval might have given better answers.

**7. A schema for each layer:**
Each layer has a schema for its data, so that the data it passes on always has the same format. The eval samples have
one too. Synthetic questions are generated and then saved in that schema. Questions from other sources are converted so
that they all maintain the same schema.

## Evaluation methodology

The numbers and models below are the ones used for the results in this README. They are set in the files in `config/`.

**Eval sets:**
Three eval sets are used.
- *Jeep Gladiator:* RAGAS uses the whole manual as its one sampled document. Claude Haiku builds a knowledge graph from
  it. Claude Sonnet then writes 100 questions, each with a reference answer and its source passages. RAGAS skipped the
  multi-hop abstract questions, because no relationships in the graph matched its condition.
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
- *Passage recall:* the share of a question's source passages that are covered. A passage is covered if at least half
  of its word pairs are in the top chunks from the source documents, taken together.

**Setup ranking:**
Setups are ranked on the validation set by passage recall. Ties are broken by chunk nDCG and then doc hit. Each
setup is also tested for a tie with the best one, using a paired bootstrap with the Holm correction.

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

Chunk and doc scores shown with chunk recall are from the previous run, under the earlier relevance rule. Passage recall
and the tables ranked by it are from the current run.

**Jeep Gladiator, ranked by passage recall:**

| Chunk (overlap) | Index | Query | Reranking | Passage recall | Chunk MRR | Doc hit | Doc recall |
|---|---|---|---|---|---|---|---|
| fixed (32) | FAISS flat | HyDE | no | 0.467 | 0.699 | 1.000 | 1.000 |
| fixed (32) | Qdrant | HyDE | no | 0.467 | 0.699 | 1.000 | 1.000 |
| fixed (32) | FAISS HNSW | HyDE | no | 0.467 | 0.690 | 1.000 | 1.000 |
| fixed (32) | FAISS IVF (4) | HyDE | no | 0.460 | 0.688 | 1.000 | 1.000 |
| fixed (32) | FAISS IVF (8) | HyDE | no | 0.460 | 0.688 | 1.000 | 1.000 |

429 of the other 431 setups are tied with the first one on passage recall.

**RAGAS:**

| Chunk (overlap) | Index | Query | Reranking | Chunk hit | Chunk recall | Chunk MRR | Doc hit | Doc recall |
|---|---|---|---|---|---|---|---|---|
| fixed (32) | FAISS HNSW | multi | yes | 0.711 | 0.087 | 0.474 | 0.776 | 0.681 |
| fixed (32) | FAISS flat | multi | yes | 0.697 | 0.085 | 0.458 | 0.776 | 0.687 |
| fixed (32) | Qdrant | multi | yes | 0.697 | 0.085 | 0.458 | 0.776 | 0.687 |
| fixed (32) | FAISS IVF (8) | rewritten | yes | 0.671 | 0.084 | 0.471 | 0.737 | 0.620 |
| fixed (32) | FAISS IVF (16) | rewritten | yes | 0.671 | 0.084 | 0.471 | 0.737 | 0.620 |

All five use fixed chunks and reranking. The scores of the five are close.

**RAGAS, ranked by passage recall:**

| Chunk (overlap) | Index | Query | Reranking | Passage recall | Chunk MRR | Doc hit | Doc recall |
|---|---|---|---|---|---|---|---|
| fixed (128) | FAISS HNSW | multi | yes | 0.080 | 0.485 | 0.789 | 0.657 |
| semantic (32) | FAISS flat | original | no | 0.079 | 0.384 | 0.711 | 0.629 |
| semantic (32) | Qdrant | original | no | 0.079 | 0.378 | 0.697 | 0.616 |
| semantic (32) | FAISS HNSW | original | no | 0.079 | 0.376 | 0.711 | 0.629 |
| fixed (128) | FAISS flat | original | yes | 0.077 | 0.510 | 0.842 | 0.711 |

All other 431 setups are tied with the first one on passage recall.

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

**FinanceBench, ranked by passage recall:**

| Chunk (overlap) | Index | Query | Reranking | Passage recall | Chunk MRR | Doc hit | Doc recall |
|---|---|---|---|---|---|---|---|
| fixed (64) | FAISS IVF (8) | HyDE | no | 0.133 | 0.071 | 0.378 | 0.378 |
| fixed (64) | FAISS IVF (16) | HyDE | no | 0.133 | 0.071 | 0.378 | 0.378 |
| fixed (64) | FAISS HNSW | HyDE | no | 0.133 | 0.066 | 0.444 | 0.444 |
| fixed (64) | FAISS flat | HyDE | no | 0.133 | 0.066 | 0.400 | 0.400 |
| fixed (64) | Qdrant | HyDE | no | 0.133 | 0.066 | 0.400 | 0.400 |

All other 431 setups are tied with the first one on passage recall.

Each table below changes one setting. The other settings stay at the best setup of that eval set. All searches are
hybrid, with BM25 added to the index.

**Chunk type:**

| Chunk type | Jeep passage recall | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall | RAGAS passage recall | FinanceBench passage recall |
|---|---|---|---|---|---|---|---|
| Fixed | 0.467 | 0.087 | 0.681 | 0.024 | 0.333 | 0.027 | 0.067 |
| Sentence | 0.387 | 0.053 | 0.681 | 0.024 | 0.444 | 0.005 | 0.044 |
| Semantic | 0.393 | 0.045 | 0.649 | 0.067 | 0.333 | 0.035 | 0.089 |

No chunk type is best on both eval sets. Each chunk type has a different number of relevant chunks. Chunk recall is
therefore not directly comparable between them.

**Overlap:**

| Overlap | Jeep passage recall | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall | RAGAS passage recall | FinanceBench passage recall |
|---|---|---|---|---|---|---|---|
| 32 | 0.467 | 0.087 | 0.681 | 0.024 | 0.356 | 0.027 | 0.044 |
| 64 | 0.447 | 0.072 | 0.617 | 0.067 | 0.333 | 0.029 | 0.089 |
| 128 | 0.420 | 0.057 | 0.657 | 0.004 | 0.333 | 0.080 | 0.022 |

On RAGAS, chunk recall falls as the overlap grows. Overlap also changes the number of relevant chunks. The cause was
not measured.

**Index:**

| Index | Jeep passage recall | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall | RAGAS passage recall | FinanceBench passage recall |
|---|---|---|---|---|---|---|---|
| FAISS flat | 0.467 | 0.085 | 0.687 | 0.044 | 0.333 | 0.023 | 0.067 |
| FAISS HNSW | 0.467 | 0.087 | 0.681 | 0.044 | 0.333 | 0.027 | 0.067 |
| FAISS IVF (4) | 0.460 | 0.079 | 0.654 | 0.046 | 0.333 | 0.027 | 0.067 |
| FAISS IVF (8) | 0.460 | 0.083 | 0.668 | 0.067 | 0.333 | 0.027 | 0.089 |
| FAISS IVF (16) | 0.460 | 0.083 | 0.668 | 0.067 | 0.333 | 0.027 | 0.089 |
| Qdrant | 0.467 | 0.085 | 0.687 | 0.044 | 0.333 | 0.023 | 0.067 |

The index changes the scores less than the chunk type does. FAISS flat and Qdrant give the same scores.

**Query type:**

| Query type | Jeep passage recall | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall | RAGAS passage recall | FinanceBench passage recall |
|---|---|---|---|---|---|---|---|
| Original | 0.427 | 0.083 | 0.668 | 0.067 | 0.333 | 0.042 | 0.089 |
| Rewritten | 0.433 | 0.080 | 0.627 | 0.004 | 0.356 | 0.036 | 0.078 |
| Multi-query | 0.380 | 0.087 | 0.681 | 0.030 | 0.444 | 0.027 | 0.067 |
| HyDE | 0.467 | 0.080 | 0.666 | 0.029 | 0.267 | 0.025 | 0.089 |

Multi-query has the highest doc recall on both eval sets. It searches with several phrasings of the question and merges
the results.

**Reranking:**

| Reranking | Jeep passage recall | RAGAS chunk recall | RAGAS doc recall | FinanceBench chunk recall | FinanceBench doc recall | RAGAS passage recall | FinanceBench passage recall |
|---|---|---|---|---|---|---|---|
| No | 0.467 | 0.064 | 0.615 | 0.067 | 0.333 | 0.025 | 0.089 |
| Yes | 0.407 | 0.087 | 0.681 | 0.051 | 0.356 | 0.027 | 0.089 |

Reranking raises both scores on RAGAS. The reranker reads the question and each chunk together, and moves the best
matches to the top. On FinanceBench the result is mixed.

### Generated answers

The best setup of each eval set answered its test questions (25% of the set).

| Eval set | Run | I do not know | Correctness | Faithfulness | Relevance |
|---|---|---|---|---|---|
| Jeep Gladiator | current | 0% | 0.973 | 0.980 | 0.980 |
| RAGAS | previous | 58% | 0.392 | 0.404 | 0.396 |
| RAGAS | current | 38% | 0.540 | 0.569 | 0.573 |
| FinanceBench | previous | 87% | 0.100 | 0.133 | 0.133 |
| FinanceBench | current | 87% | 0.133 | 0.133 | 0.133 |

Most answers are "I do not know", and each of these scored 0. The prompt asks for this reply when the context does not
contain the answer.

### Cost and time

**Build, Jeep Gladiator:** The build of the manual runs locally. It took about 2.3 minutes.

| Stage | Time | Disk |
|---|---|---|
| Ingestion | 0.7 s | 44 MB PDF, 2.2 MB of parsed text |
| Chunking, per chunk set | 3.9 to 5.1 s (fixed), 4.2 to 4.5 s (sentence), 5.7 to 6.2 s (semantic) | 16 MB |
| Embedding, per chunk set | 5.2 to 6.5 s | 21 MB |
| Indexing, per chunk set | under 1.1 s | 197 MB |

**Build, finance 10-K:** The build of 100 filings runs locally. It took about 30 minutes.

| Stage | Time | Disk |
|---|---|---|
| Ingestion | 38 s | 170 MB of PDFs, 121 MB of parsed text |
| Chunking, per chunk set | 23 s (fixed), 27 s (sentence), 2.2 min (semantic) | 808 MB |
| Embedding, per chunk set | 1.2 to 2.2 min | 885 MB |
| Indexing, per chunk set | under 65 s | 9.1 GB |

Semantic chunking is the slowest chunker, because it embeds every sentence.

**Eval dataset, Jeep Gladiator:** Generating the 100 questions cost $2.22 (Claude Haiku $0.90, Claude Sonnet $1.32) and
took about 38 minutes.

**Answer runs:**

| Eval set | Run | Generation | Judge | Mean latency per question |
|---|---|---|---|---|
| Jeep Gladiator | current | $0.062 | $0.179 | 1.2 s |
| RAGAS | previous | $0.020 | $0.063 | 1.9 s |
| RAGAS | current | $0.023 | $0.064 | 2.5 s |
| FinanceBench | previous | $0.032 | $0.104 | 1.3 s |
| FinanceBench | current | $0.034 | $0.108 | 1.7 s |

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

## MCP server

The MCP server, named `rag-retrieval`, lets an AI agent search the indexed filings. It has one tool, `retrieve`,
which takes a question and returns the best matching chunks, each with its source file and page numbers. The tool is
marked read-only, idempotent and not open-world. The query type is always `original`, so no LLM or API key is needed.

**Tool input:** two fields, `question_id` (string) and `question` (string). Questions longer than
`max_question_length` are refused.

**Config** (`mcp_server/config/mcp_server_config.yaml`):
- `setup_path`: the best setup file from the benchmark. Its chunking, embedding model, index and retrieval settings
  are used, with the `original` query type.
- `use_cache`: whether retrieved results are saved and reused. It is off by default.
- `max_question_length`: questions longer than this are refused (2,000 characters).
- `tool_description`, `server_instructions`, `question_id_description` and `question_description`: the texts the
  agent reads to know what the documents are and how to ask. Rewrite them when `setup_path` points at another dataset.

The config and the setup are read once at startup, so restart the server after a change.

**Response:** the response is sent both as JSON text content and as structured content. Its fields:
- `status`: `state` (`successful` or `failed`), `message` (the text for the agent, empty when successful) and
  `dev_msg` (the detail for the developer).
- `question_id`: the id as sent.
- `question`: the question as sent.
- `chunks`: best first. The number of chunks is the setup's `rerank_top_k` with reranking, otherwise its `top_k`.
  Each chunk has:
  - `rank`: the position in the result, counted from 1.
  - `chunk_id`.
  - `document_id`: the part of `chunk_id` before the first `_`.
  - `text`.
  - `chunk_size`: the size in tokens of the embedding model.
  - `chunk_type`: `fixed`, `sentence` or `semantic`.
  - `source`: the original file path.
  - `page_numbers`: the pages the chunk covers, counted from 1.
- `setup`: `dataset_name`, `embedding_model`, `dense_index_type` (`FAISS` or `VECTORDB`), `faiss_type` and `nprobe`
  (set for FAISS, otherwise null), `collection_name` (set for VECTORDB, otherwise null), `reranking`, `top_k`,
  `rerank_top_k` and `cross_encoder_model`.

**Errors:** these calls have `isError` set and `status.state` `failed`, with no chunks:
- An empty question: the message is "The question is empty."
- A question longer than `max_question_length`: the message is "The question is longer than 2000 characters."
- A retrieval error: the message is "Retrieval failed.", and `dev_msg` holds the error.

If the config or the setup cannot be loaded at startup, the server exits with code 1. All logs go to stderr, because
stdout carries the protocol.

**Behaviour:** only one retrieval runs at a time, so calls made at the same time wait their turn.

**How to run:**
1. Run the build and the benchmark. The benchmark saves the best setups to
   `outputs/<dataset>/setup/<setup hash>.json` and prints each as `Best setup : <path>`. Set `setup_path` to one of
   them.
2. If the setup's `dense_index_type` is `VECTORDB`, start Qdrant at the setup's `qdrant_url` (see
   [Setup and how to run](#setup-and-how-to-run)).
3. Install the library into `~/pyenv`, which already has the project's requirements:

   ```bash
   source ~/pyenv/bin/activate
   pip install -r mcp_server/requirements.txt
   ```

4. Add the server to the agent's MCP client. The command is `bash` and the argument is the script's path.

   For Claude Code:

   ```bash
   claude mcp add rag-retrieval -- bash <path to the repo>/mcp_server/scripts/mcp_server.sh
   ```

   For clients configured with an `mcpServers` JSON file, such as Claude Desktop and Cursor:

   ```json
   {
     "mcpServers": {
       "rag-retrieval": {
         "command": "bash",
         "args": ["<path to the repo>/mcp_server/scripts/mcp_server.sh"]
       }
     }
   }
   ```

The server runs over stdio, so the agent starts it and you don't start it yourself.

## Tune

`bash scripts/tune.sh` runs the build, the eval dataset step and the benchmark in one process, with the configs in
`config/` as they are. Each step's paths are passed to the next as overrides: the build's document list to the eval
dataset step, and the build manifest and the eval dataset metadata to the benchmark. So the configs need no hand
edits between steps. An error in a step stops the run. The log is `log/tune_log_<YYYY-MM-DD_HHMMSS>.txt`. What each
step does is described in the sections above.

## Ask

`bash scripts/ask.sh --question "..."` answers one question with the best setup named in `config/ask_config.yaml`.

**Config** (`config/ask_config.yaml`):
- `setup_path`: the best setup file from the benchmark.
- `pipeline_config_path`: the pipeline config, which sets the answer and judge LLMs and the cache.
- `run_answer_eval`: `true` also judges the answer on faithfulness and relevance, with paid judge calls.

Each question gets a random UUID4 id. The output has one labelled line per field: setup, question id, question,
answer, each citation, status, latency, the query, answer and judge models, the judge scores and latency, and the
cost. The retrieved chunk texts are left out. The output is also saved to `log/ask_log_<YYYY-MM-DD_HHMMSS>.txt`.

**Example** (Jeep Gladiator manual):

```
Answer : To check the engine oil level:

* Check the oil level at regular intervals, such as at every fuel stop [21].
* The best time to check is about five minutes after a fully warmed up engine is shut off [21].
* Ensure the vehicle is on level ground to improve the accuracy of the reading [21].
* Check the engine oil level under the hood [1][9][16] using the engine oil dipstick [20], ensuring the oil level is maintained within the crosshatch markings on the dipstick [8].
Citation : [1] P139576_23_JT_OM_EN_USC_DIGITAL.pdf, pages [126], chunk 735af47981a9a63e_322
Citation : [9] P139576_23_JT_OM_EN_USC_DIGITAL.pdf, pages [126], chunk 735af47981a9a63e_323
Citation : [16] P139576_23_JT_OM_EN_USC_DIGITAL.pdf, pages [142], chunk 735af47981a9a63e_366
Citation : [20] P139576_23_JT_OM_EN_USC_DIGITAL.pdf, pages [341, 342, 343], chunk 735af47981a9a63e_849
Citation : [8] P139576_23_JT_OM_EN_USC_DIGITAL.pdf, pages [343], chunk 735af47981a9a63e_850
```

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
