import dataclasses
import json
import os

from schema.chunk import Chunk
from schema.retrieved import Retrieved


def save_retrieved(retrieved_file_path: str, retrieved: Retrieved) -> None:
	"""
	Input: retrieved_file_path, the file the result is saved to; retrieved, one Retrieved.
	Output: nothing.
	What it does: saves the Retrieved as JSON to a temporary file, then renames it to retrieved_file_path, so a crash
	never leaves a half-written file.
	"""
	os.makedirs(os.path.dirname(retrieved_file_path), exist_ok=True)

	temporary_file = retrieved_file_path + ".tmp"
	with open(temporary_file, "w", encoding="utf-8") as f:
		json.dump(dataclasses.asdict(retrieved), f, indent=2)
	os.replace(temporary_file, retrieved_file_path)


def load_retrieved(retrieved_file_path: str) -> Retrieved | None:
	"""
	Input: retrieved_file_path, the file a result was saved to.
	Output: the saved Retrieved, or None if there is no file.
	What it does: reads the JSON file and builds the Retrieved and its Chunks from it.
	"""
	if not os.path.exists(retrieved_file_path):
		return None

	with open(retrieved_file_path, encoding="utf-8") as f:
		retrieved_dict = json.load(f)

	chunks = []
	for chunk_dict in retrieved_dict["chunks"]:
		chunks.append(Chunk(**chunk_dict))
	retrieved_dict["chunks"] = chunks
	return Retrieved(**retrieved_dict)
