"""Tests for Section 10 autonomous QA audit scanner."""

import os

from memristor_crossbar.audit import audit_repository


def test_audit_current_repo() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    report = audit_repository(repo_root)

    assert report.scanned_files > 0
    assert len(report.syntax_errors) == 0
    assert len(report.secret_findings) == 0


def _write_license(root) -> None:
    (root / "LICENSE").write_text("MIT License\nCopyright (c) Lakshitha Dananjaya\n")


def test_audit_reports_unreadable_file_without_crashing(tmp_path) -> None:
    _write_license(tmp_path)
    (tmp_path / "broken.py").symlink_to(tmp_path / "missing.py")

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert len(report.syntax_errors) == 1
    assert report.syntax_errors[0].startswith("broken.py: ")
    assert report.secret_findings == []


def test_audit_does_not_credit_previous_file_secret_to_unreadable_file(tmp_path) -> None:
    _write_license(tmp_path)
    secret_line = "api_key = '" + "A" * 24 + "'\n"
    (tmp_path / "leaky.py").write_text(secret_line)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "broken.py").symlink_to(tmp_path / "pkg" / "missing.py")

    report = audit_repository(str(tmp_path))

    assert report.secret_findings == ["leaky.py: Potential hardcoded token/secret"]
    assert [e.split(":")[0] for e in report.syntax_errors] == [os.path.join("pkg", "broken.py")]


def test_audit_reports_nul_byte_source_without_crashing(tmp_path) -> None:
    _write_license(tmp_path)
    (tmp_path / "nul.py").write_bytes(b"x = 1\x00\n")

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert len(report.syntax_errors) == 1
    assert report.syntax_errors[0].startswith("nul.py:")


def test_audit_reports_value_error_from_parser(tmp_path, monkeypatch) -> None:
    # Python 3.10 raises ValueError rather than SyntaxError for a NUL byte.
    import types

    import memristor_crossbar.audit as audit_mod

    def parse(*_args, **_kwargs):
        raise ValueError("source code string cannot contain null bytes")

    _write_license(tmp_path)
    (tmp_path / "nul.py").write_text("x = 1\n")
    monkeypatch.setattr(audit_mod, "ast", types.SimpleNamespace(parse=parse))

    report = audit_repository(str(tmp_path))

    assert report.syntax_errors == ["nul.py: source code string cannot contain null bytes"]
    assert not report.passed


def test_audit_scans_dot_directories_such_as_github_workflows(tmp_path) -> None:
    _write_license(tmp_path)
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "deploy.yml").write_text(
        "jobs:\n  deploy:\n    steps:\n      - run: export API_KEY='" + "A" * 24 + "'\n"
    )

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert report.secret_findings == [
        os.path.join(".github", "workflows", "deploy.yml") + ": Potential hardcoded token/secret"
    ]


def test_audit_still_skips_version_control_and_tool_directories(tmp_path) -> None:
    _write_license(tmp_path)
    secret_line = "api_key = '" + "A" * 24 + "'\n"
    for name in (".git", ".venv", ".tox", ".mypy_cache", "__pycache__"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "leaky.py").write_text(secret_line)

    report = audit_repository(str(tmp_path))

    assert report.passed
    assert report.scanned_files == 0


def test_audit_scans_json_cfg_ini_and_env_files(tmp_path) -> None:
    _write_license(tmp_path)
    key_block = "-----BEGIN " + "PRIVATE KEY-----"
    secret_line = "api_key = '" + "A" * 24 + "'\n"
    (tmp_path / "service-account.json").write_text('{"private_key": "' + key_block + '"}\n')
    (tmp_path / "setup.cfg").write_text("[upload]\n" + secret_line)
    (tmp_path / "deploy.ini").write_text("[server]\n" + secret_line)
    (tmp_path / ".env").write_text(secret_line)
    (tmp_path / ".env.local").write_text(secret_line)
    (tmp_path / "prod.env").write_text(secret_line)

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert report.scanned_files == 6
    assert sorted(report.secret_findings) == [
        ".env.local: Potential hardcoded token/secret",
        ".env: Potential hardcoded token/secret",
        "deploy.ini: Potential hardcoded token/secret",
        "prod.env: Potential hardcoded token/secret",
        "service-account.json: Private key block detected",
        "setup.cfg: Potential hardcoded token/secret",
    ]


def test_audit_finds_secrets_written_as_key_colon_value(tmp_path) -> None:
    _write_license(tmp_path)
    value = "A" * 24
    (tmp_path / "config.yml").write_text(f'service:\n  api_key: "{value}"\n')
    (tmp_path / "settings.json").write_text(f'{{"auth_token": "{value}"}}\n')
    (tmp_path / "client.py").write_text(f'CONFIG = {{"secret": "{value}"}}\n')

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert sorted(report.secret_findings) == [
        "client.py: Potential hardcoded token/secret",
        "config.yml: Potential hardcoded token/secret",
        "settings.json: Potential hardcoded token/secret",
    ]


def test_audit_ignores_type_annotations_named_like_secrets(tmp_path) -> None:
    _write_license(tmp_path)
    (tmp_path / "client.py").write_text(
        "def connect(token: str, secret: str = 'short') -> None:\n    pass\n"
    )

    report = audit_repository(str(tmp_path))

    assert report.passed
    assert report.secret_findings == []


def test_audit_finds_openssh_dsa_encrypted_and_pgp_private_keys(tmp_path) -> None:
    _write_license(tmp_path)
    kinds = {
        "openssh": "OPENSSH PRIVATE KEY",
        "dsa": "DSA PRIVATE KEY",
        "encrypted": "ENCRYPTED PRIVATE KEY",
        "pgp": "PGP PRIVATE KEY BLOCK",
        "rsa": "RSA PRIVATE KEY",
    }
    for name, label in kinds.items():
        block = (
            "-----BEGIN " + label + "-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END " + label + "-----\n"
        )
        (tmp_path / f"{name}.py").write_text(f"KEY = '''\n{block}'''\n")
    (tmp_path / "public.py").write_text(
        "KEY = '''\n-----BEGIN " + "PUBLIC KEY-----\nMFkwEwYHKoZIzj0CAQYI\n'''\n"
    )

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert sorted(report.secret_findings) == sorted(
        f"{name}.py: Private key block detected" for name in kinds
    )


def test_audit_scans_pem_key_and_ssh_key_files(tmp_path) -> None:
    _write_license(tmp_path)
    block = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
    )
    names = ["server.pem", "tls.key", "id_rsa", "id_ed25519"]
    (tmp_path / "deploy").mkdir()
    for name in names:
        (tmp_path / "deploy" / name).write_text(block)

    report = audit_repository(str(tmp_path))

    assert not report.passed
    assert report.scanned_files == len(names)
    assert sorted(report.secret_findings) == sorted(
        f"{os.path.join('deploy', name)}: Private key block detected" for name in names
    )
