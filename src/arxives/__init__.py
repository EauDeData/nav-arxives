"""Arxives: a small vision-language model that learns to answer questions by using a photo archive.

Sub-packages
------------
data      the documented input format, the builder and the in-memory collection
archive   the searchable archive (search, similar, open, find, compare, read_text) and its server
clip      CLIP embedding, fine-tuning and the CLIP baseline
programs  multi-step questions as walks over the archive's graph
play      prompts, action parsing and the turn-by-turn loop
rl        reinforcement learning of the navigator and the proposer
bench     the benchmark: builder, sealed-test guard, players and scorer
tools     averaging LoRA adapters
"""

__version__ = "0.1.0"
