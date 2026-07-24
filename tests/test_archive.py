from __future__ import annotations

from pathlib import Path

from transport_selective.archive import build_reproducibility_archive


def test_reproducibility_archive_is_byte_deterministic(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "README.md").write_text("reproduce me\n", encoding="utf-8")
    (tmp_path / "config" / "analysis.yaml").write_text(
        "project: test\n", encoding="utf-8"
    )
    (tmp_path / "src" / "analysis.py").write_text(
        "print('test')\n", encoding="utf-8"
    )

    first = build_reproducibility_archive(tmp_path)
    second = build_reproducibility_archive(tmp_path)

    assert first["archive_sha256"] == second["archive_sha256"]
    assert first["manifest_sha256"] == second["manifest_sha256"]

