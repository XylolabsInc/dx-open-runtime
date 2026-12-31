"""XyloQ file I/O. Importing this module requires only the standard library."""

from .safetensors import from_safetensors, to_safetensors
from .validate import Limit, Malformed, Policy, Unsupported
from .wire import File, Row, TrustPolicy
from .writer import Writer, assemble, write, write_sources

Reader = File

__all__ = [
    "File", "Reader", "Row", "TrustPolicy", "Writer", "Limit", "Malformed", "Policy",
    "Unsupported", "assemble", "from_safetensors", "to_safetensors", "write", "write_sources",
]
