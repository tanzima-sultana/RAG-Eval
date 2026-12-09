import datetime
import hashlib
import json
import os
import random

from common import paths
from common.args import Finance10kConverterArgs
from evaluation.eval_dataset.cache import save_eval_dataset
from evaluation.eval_dataset.cache import save_eval_dataset_metadata
from schema.eval_dataset_metadata import EvalDatasetMetadata
from schema.eval_sample import EvalSample


def convert_finance_10k(finance_10k_args: Finance10kConverterArgs) -> tuple[str, str]:
	"""
	Input: finance_10k_args, the settings of the finance_10k block of the converter config.
	Output: the path of the saved eval dataset and the path of its metadata.
	What it does: keeps the FinanceBench questions of our documents, adds unanswerable ones from other filings,
	and saves them as an eval dataset with its metadata.
	"""
	# 1. Our documents: the document id and source path of each, by the filename without .pdf
	with open(finance_10k_args.documents_path, encoding="utf-8") as f:
		all_document_ids = json.load(f)
	document_ids = all_document_ids[:finance_10k_args.dataset_size]
	documents_folder = os.path.dirname(finance_10k_args.documents_path)

	document_id_by_name = {}
	source_by_name = {}
	for document_id in document_ids:
		document_file = os.path.join(documents_folder, f"{document_id}.json")
		with open(document_file, encoding="utf-8") as f:
			document = json.load(f)
		document_name = os.path.splitext(os.path.basename(document["source"]))[0]
		document_id_by_name[document_name] = document["document_id"]
		source_by_name[document_name] = document["source"]

	# 2. The FinanceBench questions, split into those of our documents and the rest
	financebench_rows = []
	with open(finance_10k_args.questions_path, encoding="utf-8") as f:
		for line in f:
			financebench_rows.append(json.loads(line))

	our_rows = []
	other_rows = []
	for row in financebench_rows:
		if row["doc_name"] in document_id_by_name:
			our_rows.append(row)
		else:
			other_rows.append(row)

	# 3. The questions of our documents as eval samples. The context is the evidence text of each question
	eval_samples = []
	for row in our_rows:
		context = []
		for evidence in row["evidence"]:
			context.append(evidence["evidence_text"])
		eval_sample = EvalSample(
			id=row["financebench_id"],
			qus=row["question"],
			ans=str(row["answer"]),
			context=context,
			qus_type=row["question_type"],
			doc_ids=[document_id_by_name[row["doc_name"]]],
			doc_paths=[source_by_name[row["doc_name"]]],
			llm=finance_10k_args.llm,
			llm_model=finance_10k_args.llm_model
		)
		eval_samples.append(eval_sample)

	# 4. The unanswerable questions: random ones of other filings, with no document, no context and the fixed answer
	random_generator = random.Random(finance_10k_args.unanswerable_seed)
	unanswerable_rows = random_generator.sample(other_rows, finance_10k_args.n_unanswerable)
	for row in unanswerable_rows:
		eval_sample = EvalSample(
			id=row["financebench_id"],
			qus=row["question"],
			ans=finance_10k_args.unanswerable_answer,
			context=[],
			qus_type=row["question_type"],
			doc_ids=[],
			doc_paths=[],
			llm=finance_10k_args.llm,
			llm_model=finance_10k_args.llm_model
		)
		eval_samples.append(eval_sample)

	# 5. Save the eval dataset
	output_path = paths.get_output_path(finance_10k_args.output_path, finance_10k_args.dataset_name)
	eval_dataset_folder = os.path.join(output_path, "eval_dataset")
	eval_dataset_path = os.path.join(eval_dataset_folder, f"eval_dataset_{finance_10k_args.file_suffix}.json")
	eval_dataset_metadata_path = os.path.join(eval_dataset_folder, f"eval_dataset_{finance_10k_args.file_suffix}_metadata.json")
	save_eval_dataset(eval_dataset_path, eval_samples)

	# 6. Save the metadata. The generation settings do not apply to these questions, so they hold placeholders
	with open(eval_dataset_path, "rb") as f:
		content_hash = hashlib.sha256(f.read()).hexdigest()
	sorted_document_ids = sorted(document_ids)
	documents_hash = hashlib.sha256("\n".join(sorted_document_ids).encode("utf-8")).hexdigest()
	eval_dataset_metadata = EvalDatasetMetadata(
		eval_dataset_hash=content_hash[:12],
		eval_dataset_path=eval_dataset_path,
		knowledge_graph_path="none",
		content_hash=content_hash,
		n_evals_generated=len(eval_samples),
		created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
		dataset_name=finance_10k_args.dataset_name,
		dataset_size=finance_10k_args.dataset_size,
		documents_path=finance_10k_args.documents_path,
		documents_hash=documents_hash,
		eval_dataset_llm_model="none",
		eval_dataset_llm_max_tokens=0,
		eval_dataset_kg_llm_model="none",
		eval_dataset_kg_llm_max_tokens=0,
		ollama_context_length=None,
		embedding_model="none",
		n_sample_documents=0,
		n_evals_requested=len(eval_samples),
		sample_documents_seed=0,
		min_document_tokens=0,
		passage_match_chars=0,
		ragas_version="none"
	)
	save_eval_dataset_metadata(eval_dataset_metadata_path, eval_dataset_metadata)

	print(f"FinanceBench questions : {len(financebench_rows)}")
	print(f"Questions of our documents : {len(our_rows)}")
	print(f"Unanswerable questions added : {len(unanswerable_rows)}")
	print(f"Eval samples : {len(eval_samples)}")
	print(f"Eval dataset saved : {eval_dataset_path}")
	print(f"Eval dataset metadata saved : {eval_dataset_metadata_path}")
	return eval_dataset_path, eval_dataset_metadata_path
