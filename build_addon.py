from __future__ import annotations

import argparse
import ast
import re
import shutil
from pathlib import Path

PACKAGE_NAME = "blender_xv2_tools"


def _read_version(src_init: Path) -> str:
    for node in ast.parse(src_init.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "bl_info":
            return ".".join(map(str, ast.literal_eval(node.value)["version"]))
    raise ValueError(f"No bl_info version in {src_init}")


def _write_changelog(version: str, root: Path, out_dir: Path) -> None:
    src_changelog = root / "CHANGELOG.md"
    if not src_changelog.exists():
        return

    text = src_changelog.read_text(encoding="utf-8")
    match = re.search(rf"^##\s*{re.escape(version)}\s*$.*?(?=^## |\Z)", text, re.M | re.S)
    # A --version override can have no section of its own. Then ship the whole file.
    section = match.group() if match else text
    (out_dir / "CHANGELOG.md").write_text(section.strip() + "\n", encoding="utf-8")


def _gitignore_patterns(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        return []
    lines = (line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def build(
    output_dir: Path | None = None,
    version_override: str | None = None,
) -> Path:
    root = Path(__file__).parent
    src_dir = root / "src"
    if not src_dir.exists():
        raise FileNotFoundError(f"Missing source directory: {src_dir}")

    version = version_override or _read_version(src_dir / "__init__.py")

    out_dir = output_dir or (root / "build")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    _write_changelog(version, root, out_dir)

    target_dir = out_dir / PACKAGE_NAME
    patterns = _gitignore_patterns(root) + [
        "__pycache__",
        "*.pyc",
        "*.pyo",
        ".DS_Store",
        "Thumbs.db",
    ]
    shutil.copytree(src_dir, target_dir, ignore=shutil.ignore_patterns(*patterns))

    zip_path = shutil.make_archive(
        base_name=str(out_dir / f"{PACKAGE_NAME}-{version}"),
        format="zip",
        root_dir=out_dir,
        base_dir=PACKAGE_NAME,
    )
    shutil.rmtree(target_dir)
    return Path(zip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Blender addon zip.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to place build artifacts (default: ./build)",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Version string to embed in the zip name (default: read from bl_info).",
    )
    args = parser.parse_args()
    zip_path = build(args.output_dir, args.version)
    print(f"Finished: {zip_path}")


if __name__ == "__main__":
    main()
