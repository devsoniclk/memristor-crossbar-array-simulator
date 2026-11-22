"""Tests for Section 10 autonomous QA audit scanner."""

import os

from memristor_crossbar.audit import audit_repository


def test_audit_current_repo() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    report = audit_repository(repo_root)

    assert report.scanned_files > 0
    assert len(report.syntax_errors) == 0
    assert len(report.secret_findings) == 0
