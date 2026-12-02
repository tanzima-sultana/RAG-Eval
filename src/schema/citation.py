import dataclasses


@dataclasses.dataclass
class Citation:
	# The number of the context block the answer cited, the n of [n]
	number: int
	# The chunk of that block
	chunk_id: str
	# The file name of the chunk's source, without its folder
	source: str
	# The pages the chunk covers, counted from 1, as a reader sees them
	page_numbers: list[int]
