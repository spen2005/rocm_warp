"""Create an isolated ROCm core package using an ABI-matched HIP runtime."""
import argparse
import importlib.util
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("library", type=Path)
p.add_argument("destination", type=Path, help="Base path for the new package")
args = p.parse_args()
spec = importlib.util.find_spec("_rocm_sdk_core")
if spec is None or spec.origin is None:
    p.error("install ROCm SDK core in this Python environment")
stock = Path(spec.origin).parent
library = args.library.resolve(strict=True)
overlay = args.destination.resolve() / stock.name
overlay.mkdir(parents=True)
for entry in stock.iterdir():
    if entry.name not in ("lib", "__pycache__"):
        (overlay / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
lib = overlay / "lib"
lib.mkdir()
for entry in (stock / "lib").iterdir():
    if not entry.name.startswith("libamdhip64.so"):
        (lib / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
shutil.copy2(library, lib / "libamdhip64.so.7")
(lib / "libamdhip64.so").symlink_to("libamdhip64.so.7")
print(overlay.parent)
