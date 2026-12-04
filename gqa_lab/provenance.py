"""Fingerprint the source files installed by this project."""

import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class SourceVersion:
    root: Path = Path(__file__).resolve().parent

    def tags(self) -> dict[str, str]:
        files = self.root.rglob("*.py")

        digest = sha256()
        for path in sorted(files):
            relative = path.relative_to(self.root).as_posix()
            digest.update(relative.encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
        tags = {"gqa.source_sha256": digest.hexdigest()}

        if self.root.name == "gqa_lab" and (self.root.parent / ".git").exists():
            try:
                commit = self._git("rev-parse", "HEAD")
                changes = self._git("--no-optional-locks", "status", "--porcelain", "--",
                                    ".")
            except (OSError, subprocess.CalledProcessError):
                return tags
            tags["mlflow.source.git.commit"] = commit
            tags["gqa.source_dirty"] = "true" if changes else "false"
        return tags

    def _git(self, *args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=self.root, stderr=subprocess.DEVNULL, text=True,
        ).strip()
