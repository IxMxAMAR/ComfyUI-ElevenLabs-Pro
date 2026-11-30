"""Pytest config — make the package importable from a parent path.

ComfyUI-ElevenLabs-Pro has a dash in the name so we can't `import
comfyui_elevenlabs_pro` directly. Inject the repo root into sys.path so
the `shared` and `utils` modules resolve.
"""
import sys
import tempfile
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ComfyUI's folder_paths is not importable outside ComfyUI; provide a stub.
try:
    import folder_paths  # noqa: F401
except ImportError:
    _root = Path(tempfile.mkdtemp(prefix="elevenlabs_pro_tests_"))
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_input_directory = lambda: str(_root / "input")
    folder_paths.get_output_directory = lambda: str(_root / "output")
    folder_paths.get_temp_directory = lambda: str(_root / "temp")
    sys.modules["folder_paths"] = folder_paths
