import dataclasses
import json
import os

from schema.chunk import Chunk
from schema.retrieved import Retrieved


def save_retrieved(retrieved_file_path: str, retrieved: Retrieved) -> None:
	"""
	Input: retrieved_file_path; retrieved, one Retrieved.
	Output: nothing.
	What it does: saves the result without its question id, through a temporary file.
	"""
	os.makedirs(os.path.dirname(retrieved_file_path), exist_ok=True)

	retrieved_dict = dataclasses.asdict(retrieved)
	del retrieved_dict["question_id"]

	temporary_file = retrieved_file_path + ".tmp"
	with open(temporary_file, "w", encoding="utf-8") as f:
		json.dump(retrieved_dict, f, indent=2)
	os.replace(temporary_file, retrieved_file_path)


def load_retrieved(retrieved_file_path: str, question_id: str) -> Retrieved | None:
	"""
	Input: retrieved_file_path; question_id, the id of the current question.
	Output: the saved Retrieved with that id, or None if there is no file.
	What it does: reads a saved result and its chunks.
	"""
	if not os.path.exists(retrieved_file_path):
		return None

	with open(retrieved_file_path, encoding="utf-8") as f:
		retrieved_dict = json.load(f)

	chunks = []
	for chunk_dict in retrieved_dict["chunks"]:
		chunks.append(Chunk(**chunk_dict))
	retrieved_dict["chunks"] = chunks
	retrieved_dict["question_id"] = question_id
	return Retrieved(**retrieved_dict)
