"""Where things are: this repository, and the software and models that do not belong to it.

The scripts in setup/ put those into third_party/. If they are somewhere else, environment variables can say where.
"""
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def place(variable, default):
    return Path(os.environ.get(variable) or REPOSITORY / default).expanduser().absolute()


CULKAN = place("CULKAN_DIR", "../culkan")  # the source of the library
LLAMA = place("LLAMA_DIR", "third_party/llama.cpp")
LLAMA_BUILD = place("LLAMA_BUILD_DIR", LLAMA / "build")
LLAMA_LIBRARY = LLAMA_BUILD / "bin/libllama.so"
MODELS = place("GAMING_MODELS", "third_party/models")
MANISKILL_PYTHON = place("MANISKILL_PYTHON", "third_party/simulation/python/bin/python")
NETWORK = place("DRIVING_NETWORK", "third_party/segformer_b0.engine")
