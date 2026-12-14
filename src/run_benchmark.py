import dataclasses
import json
import os
import random
import statistics
import time

from common import constants
from common import paths
from common.args import FaissArgs
from common.args import QueryBenchmarkArgs
from common.args import QueryLLMArgs
from common.args import VectorDbArgs
from common.args import make_answer_eval_llm_args
from common.args import make_ollama_args
from common.args import make_query_args
from common.args import make_query_benchmark_args
from common.args import make_query_llm_args
from common.args import make_retrieval_args
from common.args import make_retrieval_benchmark_args
from common.args import make_setup_benchmark_args
from common.args import parse_benchmark_config
from evaluation.answer_evaluation import AnswerEvaluation
from evaluation.eval_dataset.cache import load_eval_dataset
from evaluation.retrieval_evaluation import RetrievalEvaluation
from evaluation.setup_ranking import rank_setups
from rag.build.chunking.cache import load_chunks
from rag.build.embedding.embedding import make_embedding_model
from rag.build.indexing.bm25_indexing import load_bm25_index_from_path
from rag.build.indexing.faiss_indexing import load_faiss_index_from_path
from rag.build.indexing.vectordb.qdrant import load_vectordb_from_path
from rag.build.manifest import load_build_manifests
from rag.serving.pipeline import Pipeline
from rag.serving.query.query import QueryTransformation
from rag.serving.retrieval.retrieval import Retrieval
from rag.serving.retrieval.single_retrieval import fuse_retrieved_chunks
from schema.eval_dataset_metadata import EvalDatasetMetadata
from schema.answer_eval import AnswerEval
from schema.manifest import BuildManifest
from schema.response import Response
from schema.retrieved import Retrieved
from schema.setup import Setup


def load_build_manifest_for_benchmark(args) -> tuple[list[BuildManifest], str]:
	"""
	Input: args, the parsed args of the benchmark config.
	Output: (build_manifests, dataset_name), the build manifests the config names and the dataset name of the first one.
	What it does: loads the build manifests from the manifest file the config names and reads the dataset name from the
	first manifest.
	"""
	print("\n\nBuild manifest")
	start_time = time.time()

	build_manifests = load_build_manifests(args.manifest_path)
	dataset_name = build_manifests[0].dataset_name
	print(f"Build manifest : {args.manifest_path}")
	print(f"Build setups : {len(build_manifests)}")
	print(f"Dataset name : {dataset_name}")

	elapsed_time = time.time() - start_time
	print("\nBuild manifest time : ", elapsed_time)
	return build_manifests, dataset_name


def load_eval_samples_for_benchmark(args, dataset_name: str) -> list:
	"""
	Input: args; dataset_name.
	Output: the eval samples.
	What it does: loads the saved eval samples the metadata names and checks the dataset.
	"""
	print("\n\nEval dataset")
	start_time = time.time()

	with open(args.eval_dataset_metadata_path, encoding="utf-8") as f:
		eval_dataset_metadata_dict = json.load(f)
	eval_dataset_metadata = EvalDatasetMetadata(**eval_dataset_metadata_dict)
	print(f"Eval dataset metadata : {args.eval_dataset_metadata_path}")

	if dataset_name != eval_dataset_metadata.dataset_name:
		raise ValueError(
			f"The build manifest is of dataset {dataset_name}, but the eval dataset metadata is of dataset "
			f"{eval_dataset_metadata.dataset_name}."
		)

	eval_samples = load_eval_dataset(eval_dataset_metadata.eval_dataset_path)
	if eval_samples is None:
		raise FileNotFoundError(
			f"No saved eval dataset at {eval_dataset_metadata.eval_dataset_path}. Run scripts/eval_dataset.sh first."
		)
	print(f"Eval dataset : {len(eval_samples)} from {eval_dataset_metadata.eval_dataset_path}")

	elapsed_time = time.time() - start_time
	print("\nEval dataset time : ", elapsed_time)
	return eval_samples


def load_queries(args, eval_samples: list) -> tuple[dict, str, QueryLLMArgs, QueryBenchmarkArgs]:
	"""
	Input: args; eval_samples.
	Output: (queries_by_eval_sample_id, query_output_path, query_llm_args, query_benchmark_args).
	What it does: makes the queries of every eval question for each query type.
	"""
	print("\n\nQuery transformation")
	query_llm_args = make_query_llm_args(args)
	query_benchmark_args = make_query_benchmark_args(args)
	if len(query_benchmark_args.query_types) == 0:
		raise ValueError("query_types is empty. It must hold at least original.")
	if constants.ORIGINAL_QUERY not in query_benchmark_args.query_types:
		raise ValueError(
			f"query_types ({query_benchmark_args.query_types}) must always hold \"{constants.ORIGINAL_QUERY}\"."
		)

	start_time = time.time()
	eval_sample_ids = []
	eval_questions = []
	for eval_sample in eval_samples:
		eval_sample_ids.append(eval_sample.id)
		eval_questions.append(eval_sample.qus)
	query_output_path = os.path.join(args.output_path, "queries")

	# Against each eval sample id, one (queries, hashes, paths) entry per query type, in the order of query_types
	queries_by_eval_sample_id = {}
	for eval_sample_id in eval_sample_ids:
		queries_by_eval_sample_id[eval_sample_id] = []

	for query_type in query_benchmark_args.query_types:
		print(f"\nQuery type : {query_type}")
		query_args = make_query_args(args, query_llm_args, query_type)
		query_transformation = QueryTransformation(query_args, query_output_path, query_benchmark_args)
		query_results = query_transformation.query_batch(eval_sample_ids, eval_questions)

		query_count = 0
		for eval_sample_id in eval_sample_ids:
			queries, query_hashes, query_paths = query_results[eval_sample_id]
			queries_by_eval_sample_id[eval_sample_id].append((queries, query_hashes, query_paths))
			query_count += len(queries)
		print(f"Queries : {query_count}")

	elapsed_time = time.time() - start_time
	print("\nQuery transformation time : ", elapsed_time)
	return queries_by_eval_sample_id, query_output_path, query_llm_args, query_benchmark_args


def split_queries_for_benchmark(
	query_benchmark_args: QueryBenchmarkArgs,
	eval_samples: list,
	queries_by_eval_sample_id: dict
) -> tuple[list, dict, list, dict]:
	"""
	Input: query_benchmark_args; eval_samples; queries_by_eval_sample_id.
	Output: the val samples and queries, and the test samples and queries.
	What it does: splits the questions with a fixed seed, or uses all of them for both.
	"""
	print("\n\nQuery split")

	if not query_benchmark_args.query_split:
		print(f"No query split : val and test are all {len(eval_samples)} eval samples")
		return eval_samples, queries_by_eval_sample_id, eval_samples, queries_by_eval_sample_id

	# 1. Validate the percentages
	val_percentage = query_benchmark_args.val_queries_percentage
	test_percentage = query_benchmark_args.test_queries_percentage
	if val_percentage <= 0 or test_percentage <= 0:
		raise ValueError(
			f"val_queries_percentage ({val_percentage}) and test_queries_percentage ({test_percentage}) must each be "
			"more than 0."
		)
	if val_percentage + test_percentage > 100:
		raise ValueError(
			f"val_queries_percentage ({val_percentage}) plus test_queries_percentage ({test_percentage}) must not be "
			"more than 100."
		)

	# 2. The val and test counts, the rounded percentages of the eval samples
	eval_sample_count = len(eval_samples)
	val_count = round(eval_sample_count * val_percentage / 100)
	test_count = round(eval_sample_count * test_percentage / 100)
	if val_count < 1 or test_count < 1:
		raise ValueError(
			f"{val_percentage} percent val and {test_percentage} percent test of {eval_sample_count} eval samples give "
			f"{val_count} val and {test_count} test. Each must be at least 1."
		)
	if val_count + test_count > eval_sample_count:
		raise ValueError(
			f"The val count ({val_count}) plus the test count ({test_count}) must not be more than the number of eval "
			f"samples ({eval_sample_count})."
		)

	# 3. Shuffle a copy of the eval samples with a fixed seed, then take val first and test next
	shuffled_eval_samples = []
	for eval_sample in eval_samples:
		shuffled_eval_samples.append(eval_sample)
	random_generator = random.Random(constants.TUNING_SPLIT_SEED)
	random_generator.shuffle(shuffled_eval_samples)

	val_eval_samples = shuffled_eval_samples[:val_count]
	test_eval_samples = shuffled_eval_samples[val_count:val_count + test_count]

	# 4. The queries of each side
	val_queries_by_eval_sample_id = {}
	for eval_sample in val_eval_samples:
		val_queries_by_eval_sample_id[eval_sample.id] = queries_by_eval_sample_id[eval_sample.id]
	test_queries_by_eval_sample_id = {}
	for eval_sample in test_eval_samples:
		test_queries_by_eval_sample_id[eval_sample.id] = queries_by_eval_sample_id[eval_sample.id]

	print(f"Val eval samples : {len(val_eval_samples)}, test eval samples : {len(test_eval_samples)}")
	return val_eval_samples, val_queries_by_eval_sample_id, test_eval_samples, test_queries_by_eval_sample_id


def run_benchmark(
	args,
	build_manifests: list[BuildManifest],
	dataset_name: str,
	eval_samples: list,
	queries_by_eval_sample_id: dict,
	query_output_path: str,
	query_llm_args: QueryLLMArgs,
	query_benchmark_args: QueryBenchmarkArgs
) -> list[str]:
	"""
	Input: args; build_manifests; dataset_name; eval_samples; queries and query settings.
	Output: the file paths of the best setups, best first.
	What it does: retrieves and scores every setup, then ranks and saves the best.
	"""
	# 1. The chunks and indexes of every build setup in the manifest, one build hash at a time. One of FAISS and the
	# vector DB can be None
	print("\n\nLoad build setups")
	start_time = time.time()

	setups = []

	# The question trace, written once at the end. Each question, query and chunk text is stored once and the
	# setup and question records refer to them by id
	trace_questions = {}
	trace_queries = {}
	trace_chunks = {}
	trace_setup_question_records = []
	for build_manifest in build_manifests:
		print(f"\nBuild hash : {build_manifest.build_hash}")

		chunks = load_chunks(build_manifest.chunk_entry.path, build_manifest.chunk_entry.hash)
		if chunks is None:
			raise FileNotFoundError(
				f"No saved chunks in {build_manifest.chunk_entry.path}. Run scripts/build.sh first."
			)
		print(f"Chunks : {len(chunks)}")

		embedding_model = make_embedding_model(build_manifest.embedder)

		bm25_index = load_bm25_index_from_path(build_manifest.bm25_index_entry.path)

		dense_index_type = None
		dense_index = None

		faiss_args = None
		if build_manifest.faiss_index_entry is not None:
			dense_index_type = "FAISS"
			faiss_args = FaissArgs(
				faiss_type=build_manifest.faiss_index_entry.faiss_type,
				index_path=build_manifest.faiss_index_entry.path,
				nprobe=args.nprobe
			)
			dense_index = load_faiss_index_from_path(
				build_manifest.faiss_index_entry.faiss_type,
				build_manifest.faiss_index_entry.path,
				embedding_model,
				faiss_args.nprobe
			)

		vectordb_args = None
		if build_manifest.vectordb_index_entry is not None:
			dense_index_type = "VECTORDB"
			vectordb_args = VectorDbArgs(
				collection_name=build_manifest.vectordb_index_entry.path,
				qdrant_url=build_manifest.vectordb_index_entry.args.qdrant_url
			)
			dense_index = load_vectordb_from_path(
				build_manifest.vectordb_index_entry.path,
				embedding_model,
				build_manifest.vectordb_index_entry.args.qdrant_url
			)

		# The retrieved results of every reranking value, for the queries of every query type
		retrieved_output_path = os.path.join(args.output_path, "retrieved")
		retrieval_evaluation = RetrievalEvaluation(args.rerank_top_k)
		retrieval_benchmark_args = make_retrieval_benchmark_args(args)
		for reranking in retrieval_benchmark_args.reranking_values:
			print(f"\nReranking : {reranking}")
			retrieval_args = make_retrieval_args(args, reranking)
			retrieval = Retrieval(retrieval_args, retrieved_output_path, retrieval_benchmark_args)

			for query_type_index in range(len(query_benchmark_args.query_types)):
				query_type = query_benchmark_args.query_types[query_type_index]
				query_args = make_query_args(args, query_llm_args, query_type)
				retrieved_count = 0
				for eval_sample in eval_samples:

					queries, query_hashes, query_paths = queries_by_eval_sample_id[eval_sample.id][query_type_index]

					retrieved_results = []
					query_trace_records = []
					for query_index in range(len(queries)):

						# A HyDE answer the LLM refused to write is not searched
						if query_type == constants.HYDE_QUERY and queries[query_index].transformed_query == constants.I_DONT_KNOW:
							continue

						retrieved, retrieved_hash, retrieved_path = retrieval.retrieve(
							queries[query_index],
							query_hashes[query_index],
							build_manifest.build_hash,
							chunks,
							embedding_model,
							bm25_index,
							dense_index,
							dense_index_type
						)
						retrieved_count += 1
						retrieved_results.append(retrieved)

						query_hash = query_hashes[query_index]
						trace_queries[query_hash] = {
							"query_type": queries[query_index].query_type,
							"transformed_query": queries[query_index].transformed_query
						}
						query_chunk_ids = []
						for chunk in retrieved.chunks:
							query_chunk_ids.append(chunk.chunk_id)
							trace_chunks[chunk.chunk_id] = chunk.chunk_texts
						query_trace_records.append({
							"query_hash": query_hash,
							"retrieved_chunk_ids": query_chunk_ids
						})

					# One result per question. With nothing retrieved it scores 0
					fused_retrieved = Retrieved(
						question_id=eval_sample.id,
						reranking=retrieval_args.reranking,
						top_k=retrieval_args.top_k,
						rerank_top_k=retrieval_args.rerank_top_k,
						chunks=fuse_retrieved_chunks(retrieved_results)
					)
					retrieved_eval = retrieval_evaluation.evaluate(fused_retrieved, eval_sample, chunks)

					# Setup
					# build hash, embedder_args, chunk_hash, chunk_path, bm25_index_path, dense_index_type, faiss_args, vectordb_args,
					# query_args, query_output_path, retrieval_args, retrieved_output_path, retrieved_eval
					setup_hash = paths.get_setup_hash(build_manifest.build_hash, query_args, retrieval_args)
					setup = Setup(
						setup_hash=setup_hash,
						build_hash=build_manifest.build_hash,
						embedder_args=build_manifest.embedder,
						chunk_hash=build_manifest.chunk_entry.hash,
						chunk_path=build_manifest.chunk_entry.path,
						bm25_index_path=build_manifest.bm25_index_entry.path,
						dense_index_type=dense_index_type,
						faiss_args=faiss_args,
						vectordb_args=vectordb_args,
						query_args=query_args,
						query_output_path=query_output_path,
						retrieval_args=retrieval_args,
						retrieved_output_path=retrieved_output_path,
						retrieved_eval=retrieved_eval,
						question_id=eval_sample.id
					)
					setups.append(setup)

					# Print the chunk-level and doc-level scores of this setup and question
					chunk_level = retrieved_eval.chunk_level
					doc_level = retrieved_eval.doc_level
					print(
						f"Eval : setup {setup_hash} | question {eval_sample.id} | reranking {retrieval_args.reranking} | "
						f"query type {query_type} | "
						f"chunk hit {chunk_level.hit} | chunk precision {chunk_level.precision} | "
						f"passage recall {chunk_level.passage_recall} | chunk mrr {chunk_level.mrr} | chunk ndcg {chunk_level.ndcg} | "
						f"chunk first_relevant_rank {chunk_level.first_relevant_rank} | "
						f"doc hit {doc_level.hit} | doc precision {doc_level.precision} | "
						f"doc recall {doc_level.recall} | doc mrr {doc_level.mrr} | doc ndcg {doc_level.ndcg} | "
						f"doc first_relevant_rank {doc_level.first_relevant_rank}"
					)

					# Question trace record: the question, its context passages, then this setup's queries, fused chunks and evals
					trace_questions[eval_sample.id] = {
						"question": eval_sample.qus,
						"answer": eval_sample.ans,
						"context_passages": eval_sample.context,
						"doc_ids": eval_sample.doc_ids
					}
					fused_chunk_ids = []
					for chunk in fused_retrieved.chunks:
						fused_chunk_ids.append(chunk.chunk_id)
						trace_chunks[chunk.chunk_id] = chunk.chunk_texts
					trace_setup_question_records.append({
						"setup_hash": setup_hash,
						"build_hash": build_manifest.build_hash,
						"reranking": retrieval_args.reranking,
						"query_type": query_type,
						"question_id": eval_sample.id,
						"queries": query_trace_records,
						"fused_chunk_ids": fused_chunk_ids,
						"scored_chunk_count": retrieval_evaluation.rerank_top_k,
						"retrieved_eval": dataclasses.asdict(retrieved_eval)
					})

				print(f"Query type : {query_benchmark_args.query_types[query_type_index]}, retrieved : {retrieved_count}")

	elapsed_time = time.time() - start_time
	print("\nLoad build setups time : ", elapsed_time)

	# The question trace files
	trace_folder = os.path.join("log", "question_trace")
	os.makedirs(trace_folder, exist_ok=True)
	trace_files = [
		("questions.json", trace_questions),
		("queries.json", trace_queries),
		("chunks.json", trace_chunks),
		("setup_question_records.json", trace_setup_question_records)
	]
	for trace_file_name, trace_content in trace_files:
		trace_file_path = os.path.join(trace_folder, trace_file_name)
		with open(trace_file_path, "w") as trace_file:
			json.dump(trace_content, trace_file, indent=1)
		print(f"Question trace saved : {trace_file_path}")

	# 2. Rank the setups; the ranking saves the top ones, one file each, and returns the paths of those files
	print("\n\nSetup ranking")
	start_time = time.time()

	setup_benchmark_args = make_setup_benchmark_args(args)
	best_setup_paths = rank_setups(setups, setup_benchmark_args.n_top_setups, args.output_path, dataset_name)

	elapsed_time = time.time() - start_time
	print("\nSetup ranking time : ", elapsed_time)

	return best_setup_paths


def print_test_summary(best_setup_path: str, responses: list[Response], answer_evals: list[AnswerEval]) -> None:
	"""
	Input: best_setup_path; responses, one per test question; answer_evals, one per test question.
	Output: nothing.
	What it does: prints the question counts, the mean of each score, the latency and the cost of the test questions.
	"""
	print(f"\nTest summary : {best_setup_path}")
	if len(responses) == 0:
		print("No test questions.")
		return

	successful_count = 0
	cached_count = 0
	latencies = []
	costs = []
	for response in responses:
		if response.status.state == "successful":
			successful_count += 1
		if response.answer_model.cache_hit:
			cached_count += 1
		latencies.append(response.latency.total_seconds)
		costs.append(response.cost_usd)
	failed_count = len(responses) - successful_count
	print(f"  questions : {len(responses)} (successful {successful_count}, failed {failed_count}, answers from cache {cached_count})")

	for metric_name in answer_evals[0].scores:
		scores = []
		for answer_eval in answer_evals:
			scores.append(answer_eval.scores[metric_name])
		print(f"  {metric_name} : mean {statistics.mean(scores):.4f}")

	# A percentile needs at least 2 values
	p95_latency = latencies[0]
	if len(latencies) > 1:
		p95_latency = statistics.quantiles(latencies, n=100, method="inclusive")[94]
	print(
		f"  latency : mean {statistics.mean(latencies):.4f} s, p50 {statistics.median(latencies):.4f} s, "
		f"p95 {p95_latency:.4f} s"
	)
	print(f"  cost per question : mean ${statistics.mean(costs):.6f}")
	print(f"  total cost : ${sum(costs):.6f}")


def main_benchmark(args) -> None:
	"""
	Input: args, the parsed args of the benchmark config.
	Output: nothing.
	What it does: loads the build manifests, the eval samples and the queries, runs the benchmark on val, then answers
	and judges the test questions with each best setup.
	"""
	build_manifests, dataset_name = load_build_manifest_for_benchmark(args)
	eval_samples = load_eval_samples_for_benchmark(args, dataset_name)
	queries_by_eval_sample_id, query_output_path, query_llm_args, query_benchmark_args = load_queries(args, eval_samples)

	val_eval_samples, val_queries_by_eval_sample_id, test_eval_samples, test_queries_by_eval_sample_id = split_queries_for_benchmark(
		query_benchmark_args,
		eval_samples,
		queries_by_eval_sample_id
	)
	
	best_setup_paths = run_benchmark(
		args,
		build_manifests,
		dataset_name,
		val_eval_samples,
		val_queries_by_eval_sample_id,
		query_output_path,
		query_llm_args,
		query_benchmark_args
	)

	# The judge of the answers, built once for every best setup
	answer_evaluation = AnswerEvaluation(
		make_answer_eval_llm_args(args),
		make_ollama_args(args),
		os.path.join(args.output_path, "answer_evals")
	)

	# loop over best_setup_paths
	for best_setup_path in best_setup_paths:
		print(f"\nBest setup : {best_setup_path}")
		pipeline = Pipeline(args.pipeline_config_path, best_setup_path)

		answers_by_eval_sample_id = {}
		retrieved_contexts_by_eval_sample_id = {}
		responses = []
		for eval_sample in test_eval_samples:
			# The live eval stays off: the benchmark judges the answers itself, with the reference answers
			response = pipeline.invoke(eval_sample.id, eval_sample.qus, run_answer_eval=False, use_cache=True)
			responses.append(response)

			answers_by_eval_sample_id[eval_sample.id] = response.answer.answer_texts
			retrieved_contexts_by_eval_sample_id[eval_sample.id] = response.retrieved_context_texts
			print(f"Question id : {eval_sample.id}")
			print(f"Question : {response.question}")
			print(f"Answer : {response.answer.answer_texts}")

			for citation in response.citations:
				print(f"Citation : [{citation.number}] {citation.source}, pages {citation.page_numbers}, chunk {citation.chunk_id}")
				
			print(f"Status : {response.status}")
			print(f"Latency : {response.latency}")
			print(f"Query model : {response.query_model}")
			print(f"Answer model : {response.answer_model}")
			print(f"Cost USD : {response.cost_usd}")

		answer_evals = answer_evaluation.evaluate(
			test_eval_samples,
			answers_by_eval_sample_id,
			retrieved_contexts_by_eval_sample_id
		)
		for answer_eval in answer_evals:
			print(f"Answer eval : {answer_eval.question_id} {answer_eval.scores}")

		print_test_summary(best_setup_path, responses, answer_evals)


if __name__ == "__main__":
	print("\n ------------- Benchmark -------- \n")
	start = time.time()

	"""
	Input: --config and any override flags from the command line.
	Output: nothing.
	What it does: parses the benchmark config and runs the benchmark.
	"""
	args = parse_benchmark_config()
	main_benchmark(args)

	elapsed_time = time.time() - start
	print("\n\nElapsed time : ", elapsed_time)
