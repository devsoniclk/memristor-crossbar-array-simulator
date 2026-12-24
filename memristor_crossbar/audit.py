"""Autonomous Security, Provenance, and Code Integrity Audit Scanner."""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field


@dataclass
class AuditReport:
    """Outcome of codebase security and provenance audit."""

    passed: bool
    scanned_files: int
    syntax_errors: list[str] = field(default_factory=list)
    secret_findings: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    license_found: bool = False
    author_verified: bool = False

    @property
    def license_ok(self) -> bool:
        return self.license_found

    @property
    def details(self) -> list[str]:
        return self.issues


SECRET_PATTERNS = [
    # PEM and OpenPGP armour headers: PKCS#8, RSA, EC, DSA, OPENSSH, ENCRYPTED, PGP.
    (
        re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
        "Private key block detected",
    ),
    (
        re.compile(
            r"(?:api[_-]?key|secret|token)['\"]?\s*[:=]\s*['\"][A-Za-z0-9+/=]{20,}['\"]",
            re.IGNORECASE,
        ),
        "Potential hardcoded token/secret",
    ),
]


# Version control metadata, virtual environments, build output and tool caches.
# Other dot directories such as .github are part of the project and get scanned.
SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "venv",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        ".eggs",
        ".tox",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".hypothesis",
    }
)

# Text files scanned for secrets besides Python sources. Names such as
# .env.local and .env.production are scanned as well.
SCANNED_TEXT_SUFFIXES = (
    ".toml",
    ".md",
    ".yml",
    ".yaml",
    ".json",
    ".cfg",
    ".ini",
    ".env",
    ".pem",
    ".key",
)

# Default file names ssh-keygen gives private keys, which have no suffix.
SCANNED_KEY_FILENAMES = frozenset({"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"})


def audit_repository(target_path: str = ".") -> AuditReport:
    """Execute static syntax check and security scan across the repository."""
    root_dir = os.path.abspath(target_path)
    syntax_errors: list[str] = []
    secret_findings: list[str] = []
    issues: list[str] = []
    scanned_count = 0

    license_path = os.path.join(root_dir, "LICENSE")
    license_found = os.path.isfile(license_path)
    author_verified = False

    if license_found:
        with open(license_path, "r", encoding="utf-8", errors="ignore") as f:
            lic_text = f.read()
            if "Lakshitha Dananjaya" in lic_text:
                author_verified = True
            else:
                issues.append("LICENSE does not attribute Lakshitha Dananjaya.")
    else:
        issues.append("Missing LICENSE file.")

    for dirpath, dirs, filenames in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS]
        for fname in filenames:
            if fname.endswith(".py"):
                scanned_count += 1
                fpath = os.path.join(dirpath, fname)
                rel_path = os.path.relpath(fpath, root_dir)

                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        code = f.read()
                except (OSError, UnicodeDecodeError) as e:
                    # Nothing was read, so there is nothing to parse or scan.
                    syntax_errors.append(f"{rel_path}: {e}")
                    continue

                try:
                    # Syntax validation via AST
                    ast.parse(code, filename=rel_path)
                except SyntaxError as e:
                    syntax_errors.append(f"{rel_path}:{e.lineno}: {e.msg}")
                except ValueError as e:
                    # Python 3.10 raises ValueError, not SyntaxError, for source
                    # that holds a NUL byte.
                    syntax_errors.append(f"{rel_path}: {e}")

                # Secret scanning
                for pattern, desc in SECRET_PATTERNS:
                    if pattern.search(code):
                        secret_findings.append(f"{rel_path}: {desc}")

            elif (
                fname.endswith(SCANNED_TEXT_SUFFIXES)
                or fname.startswith(".env.")
                or fname in SCANNED_KEY_FILENAMES
            ):
                scanned_count += 1
                fpath = os.path.join(dirpath, fname)
                rel_path = os.path.relpath(fpath, root_dir)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    for pattern, desc in SECRET_PATTERNS:
                        if pattern.search(content):
                            secret_findings.append(f"{rel_path}: {desc}")
                except (OSError, UnicodeDecodeError):
                    continue

    passed = len(syntax_errors) == 0 and len(secret_findings) == 0 and license_found
    return AuditReport(
        passed=passed,
        scanned_files=scanned_count,
        syntax_errors=syntax_errors,
        secret_findings=secret_findings,
        issues=issues,
        license_found=license_found,
        author_verified=author_verified,
    )
