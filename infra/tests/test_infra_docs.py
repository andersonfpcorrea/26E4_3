from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from re import MULTILINE, compile
from types import ModuleType

import pytest
from infra.target import WORKSPACE_ROOT
from pymupdf import open as open_pdf

REPORT_DIR = WORKSPACE_ROOT / "docs" / "report"
BUILD = REPORT_DIR / "build.py"
README = WORKSPACE_ROOT / "README.md"
PDF_NAME = "anderson_correa_ai-agents_langgraph-multiagent.pdf"
LINK = compile(r"\[[^\]]*\]\(([^)\s]+)\)")
PLACEHOLDER = compile(r"PENDENTE \(execução ao vivo\) \[(L\d+)\]")
LEDGER_ID = compile(r"\bP\d(?:-R\d+)?\b|\bR\d{1,2}[bc]?\b|\b[Rr]uling\b")


def _build_module() -> ModuleType:
    spec = spec_from_file_location("report_build", BUILD)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build() -> ModuleType:
    return _build_module()


@pytest.fixture(scope="module")
def report(build: ModuleType) -> str:
    return build.expand(build.SOURCE)


def test_the_report_embeds_the_generated_offline_table_with_its_source(
    build: ModuleType, report: str
) -> None:
    generated = (REPORT_DIR / "results" / "offline.md").read_text()
    assert generated.startswith("Fonte: execução offline")
    assert generated.strip() in report
    source = build.SOURCE.read_text()
    assert "<!-- include: results/offline.md -->" in source
    assert not compile(r"^\| (single|flat|hierarchical)/", MULTILINE).search(source)


def test_the_pattern_audit_is_part_of_the_report(report: str) -> None:
    audit = (REPORT_DIR / "pattern-audit.md").read_text()
    assert "Tabela de auditoria" in audit
    assert "##### Tabela de auditoria" in report


def test_the_live_run_filled_every_placeholder(report: str) -> None:
    assert PLACEHOLDER.findall(report) == []
    assert "## Execução ao vivo: situação" in report


def test_the_report_embeds_the_generated_live_table_with_its_source(
    build: ModuleType, report: str
) -> None:
    generated = (REPORT_DIR / "results" / "live.md").read_text()
    assert generated.startswith("Fonte: execução ao vivo")
    assert generated.strip() in report
    assert "<!-- include: results/live.md -->" in build.SOURCE.read_text()


def test_the_report_cites_no_ledger_ids(report: str) -> None:
    assert LEDGER_ID.findall(report) == []


def test_include_shifts_headings_outside_code_and_wraps_code(
    build: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "part.md").write_text("# Title\n\n```\n# not a heading\n```\n\n## Sub\n")
    (tmp_path / "log.txt").write_text("line one\n")
    main = tmp_path / "main.md"
    main.write_text(
        "## Top\n\n<!-- include: part.md shift=2 -->\n\n<!-- include-code: log.txt -->\n"
    )
    expanded = build.expand(main)
    assert "### Title" in expanded
    assert "#### Sub" in expanded
    assert "# not a heading" in expanded and "### not a heading" not in expanded
    assert "```text\nline one\n```" in expanded


def test_wide_tables_are_split_without_changing_a_cell(build: ModuleType) -> None:
    table = "| v | a | b | c |\n| --- | --- | --- | --- |\n| x | 1 | 2 | 3 |\n"
    split = build.split_wide_tables("before\n" + table + "after\n", max_columns=3)
    assert "| v | a | b |\n| --- | --- | --- |\n| x | 1 | 2 |" in split
    assert "| v | c |\n| --- | --- |\n| x | 3 |" in split
    assert split.startswith("before\n") and split.rstrip().endswith("after")
    assert build.split_wide_tables(table, max_columns=4) == table


def test_long_code_lines_are_folded_without_losing_text(build: ModuleType) -> None:
    long = "x" * 10 + "y" * 10
    markdown = f"{long}\n```text\n{long}\nshort\n```\n"
    folded = build.wrap_code(markdown, width=12)
    assert folded.startswith(long + "\n")
    assert "```text\nxxxxxxxxxxyy\n    yyyyyyyy\nshort\n```" in folded


def test_a_missing_include_fails_the_build(build: ModuleType, tmp_path: Path) -> None:
    main = tmp_path / "main.md"
    main.write_text("<!-- include: absent.md -->\n")
    with pytest.raises(FileNotFoundError):
        build.expand(main)


def test_build_writes_the_course_pdf_name(build: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "part.md").write_text("Tabela gerada: ação, verificação.\n")
    main = tmp_path / "main.md"
    main.write_text("# Relatório\n\n## 1.1 Seção\n\n<!-- include: part.md -->\n")
    pdf = build.build(main, tmp_path / "out")
    assert pdf == tmp_path / "out" / PDF_NAME
    assert pdf.read_bytes().startswith(b"%PDF")


def test_the_report_itself_builds_with_its_generated_table(
    build: ModuleType, tmp_path: Path
) -> None:
    pdf = build.build(build.SOURCE, tmp_path)
    with open_pdf(pdf) as document:
        text = " ".join(page.get_text() for page in document)
    assert pdf.name == PDF_NAME
    assert "valida o pipeline, não a qualidade do modelo" in text
    assert "Execução ao vivo: situação" in text


def test_make_report_runs_the_build() -> None:
    makefile = (WORKSPACE_ROOT / "Makefile").read_text()
    assert compile(r"^report:\n\tuv run .*docs/report/build\.py", MULTILINE).search(makefile)


def test_readme_relative_links_resolve() -> None:
    links = [
        target.split("#", 1)[0]
        for target in LINK.findall(README.read_text())
        if not target.startswith(("http://", "https://", "#", "mailto:"))
    ]
    assert links
    assert [link for link in links if not (WORKSPACE_ROOT / link).exists()] == []
