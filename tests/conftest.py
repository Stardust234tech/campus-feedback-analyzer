"""Global pytest configuration and early Windows DLL initialization."""
import os

try:
    import faiss  # noqa: F401 - Pre-load FAISS SWIG C++ DLL early to avoid Windows 0xc0000008 conflicts
except ImportError:
    pass
