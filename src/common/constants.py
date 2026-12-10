# 2. Embedder

# Embedding providers
HUGGINGFACE_EMBEDDING="huggingface"

# 2. Chunking

# Chunking frameworks: "" uses the built-in chunkers
NO_FRAMEWORK=""
LANGCHAIN_FRAMEWORK="langchain"
RAG_FRAMEWORK="rag"
RAGAS_FRAMEWORK="ragas"

FIXED_CHUNKING="fixed"
SENTENCE_CHUNKING="sentence"
SEMANTIC_CHUNKING="semantic"

MIN_CHUNK_SIZE=128
MAX_CHUNK_SIZE=256
FIXED_CHUNK_OVERLAP=32
# Semantic chunking starts a new chunk where the distance between neighbouring sentences is above this percentile
SEMANTIC_BREAKPOINT_PERCENTILE=95

# 4. Indexing

FAISS_FLATIP_INDEX="faiss_flatip"
FAISS_IVF_INDEX="faiss_ivf"
FAISS_HNSW_INDEX="faiss_hnsw"
BM25_INDEX="bm25"
QDRANT_INDEX="qdrant"

IVF_NLIST_MULTIPLIER=[4, 8, 16]
HNSW_M=32
HNSW_EF_CONSTRUCTION=200
BM25_K1=1.5
BM25_B=0.75
BM25_TOKENIZER="whitespace"
QDRANT_BATCH_SIZE=256

# Qdrant server started with the qdrant-docker skill
QDRANT_URL="http://localhost:6333"

# Eval

# Number of eval QnA items, saved as {output_path}/eval_qna_{SAMPLE_DOCUMENTS}_{N_EVAL_SAMPLES}_{qna_llm_model}_{EVAL_QNA_MODEL}.json
N_EVAL_SAMPLES=50

# Local HuggingFace SentenceTransformer model RAGAS uses to build its knowledge graph
EVAL_QNA_MODEL="all-MiniLM-L6-v2"
# Number of documents randomly picked from the dataset for RAGAS to generate the eval QnA from
SAMPLE_DOCUMENTS=200

# 5. Query

# Number of phrasings the query LLM writes for each eval question
N_MULTI_QUS=3
# Stored as the HyDE answer when the query LLM still refuses to write one, so retrieval skips it
I_DONT_KNOW="I don't know"

# 6. Retrieval

# Query types searched for each eval question, one per Query field
ORIGINAL_QUERY="original"
REWRITTEN_QUERY="rewritten"
MULTI_QUERY="multi"
HYDE_QUERY="hyde"
# Retrieval types
DENSE_RETRIEVAL="dense"
BM25_RETRIEVAL="bm25"
HYBRID_RETRIEVAL="hybrid"

# Seed for the tuning / held-out split, so every run gets the same split
TUNING_SPLIT_SEED=42

# Number of chunks each retriever returns for a query
TOP_K=20
# Number of chunks kept after the cross-encoder reranks the TOP_K chunks
RERANK_TOP_K=5

# Share of the word pairs that must be shared: of a passage's for a chunk or the top chunks to cover it, or of a
# chunk's own for the chunk to lie in the passage
CHUNK_CONTEXT_OVERLAP_THRESHOLD=0.5
# A chunk needs this many word pairs to count as relevant by lying in a passage
MIN_CHUNK_BIGRAMS=20
# Words and numbers of a text, keeping the commas and points inside a number
EVAL_TOKEN_PATTERN=r"\d+(?:[.,]\d+)*|\w+"
# Words left out before texts are compared
EVAL_ARTICLES=["a", "an", "the"]

# Setup ranking: resamples of the paired test and of the confidence intervals, their seed and the significance level
PAIRED_TEST_RESAMPLES=50000
CONFIDENCE_INTERVAL_RESAMPLES=1000
BOOTSTRAP_SEED=42
SIGNIFICANCE_LEVEL=0.05

# Number of best plain setups and of best reranked setups whose retrieved outputs go on to the next layers
N_RETRIEVAL_EVALUATION=1
