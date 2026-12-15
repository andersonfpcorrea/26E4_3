"""Build the course report PDF from its Markdown sources, offline and in pure Python.

The report is written in Markdown under docs/report. Its main source pulls other files in
with include directives on a line of their own, resolved relative to the including file:

- `<!-- include: path -->` inserts a Markdown file, optionally `shift=N` levels deeper, so a
  standalone document (the pattern audit) can sit under a report section; headings inside
  fenced code are left alone.
- `<!-- include-code: path -->` inserts a text file verbatim as a fenced code block, for
  logs and recorded terminal output.

Generated material (the evaluation tables under results/) is only ever included, never
copied, so every number in the PDF comes from the file the evaluation wrote, together with
the source label that file carries. A missing include fails the build instead of leaving a
silent hole. Rendering uses markdown-pdf on PyMuPDF, which runs without system tools or
network access; it does not render Mermaid, so the report draws its diagrams as text.
"""

from pathlib import Path
from re import compile
from sys import argv

from markdown_pdf import MarkdownPdf, Section

REPORT_DIR = Path(__file__).resolve().parent
SOURCE = REPORT_DIR / "relatorio.md"
PDF_NAME = "anderson_correa_ai-agents_langgraph-multiagent.pdf"
TITLE = "Sistema multiagente de resposta a incidentes com LangGraph"
AUTHOR = "Anderson Correa"
MAX_DEPTH = 8
MAX_COLUMNS = 6
CODE_WIDTH = 96
CONTINUATION = "    "

_DIRECTIVE = compile(r"^<!-- (include|include-code): (\S+)(?: shift=(\d))? -->$")
_HEADING = compile(r"^(#{1,6}) ")
_FENCE = compile(r"^(```|~~~)")

STYLE = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.35; }
h1 { font-size: 18pt; }
h2 { font-size: 14pt; margin-top: 14pt; }
h3 { font-size: 12pt; margin-top: 10pt; }
h4, h5, h6 { font-size: 10.5pt; }
code { font-family: monospace; font-size: 8.5pt; }
td code, th code { font-size: 7pt; }
pre { font-family: monospace; font-size: 7.5pt; background-color: #f4f4f4; }
table { border-collapse: collapse; font-size: 7pt; margin-bottom: 8pt; }
th, td { border: 1px solid #999999; padding: 2px; }
blockquote { color: #444444; }
"""


def expand(path: Path, depth: int = 0) -> str:
    """The Markdown of path with every include directive replaced by what it names.

    Includes nest up to MAX_DEPTH levels; deeper nesting raises RecursionError, and an
    include naming a file that does not exist raises FileNotFoundError.
    """
    if depth > MAX_DEPTH:
        raise RecursionError(f"includes nested deeper than {MAX_DEPTH} at {path}")
    lines: list[str] = []
    for line in path.read_text().splitlines():
        directive = _DIRECTIVE.match(line.strip())
        if directive is None:
            lines.append(line)
            continue
        kind, target, shift = directive.groups()
        included = (path.parent / target).resolve()
        if not included.is_file():
            raise FileNotFoundError(f"{path} includes {target}, which does not exist")
        if kind == "include-code":
            lines += ["```text", included.read_text().rstrip("\n"), "```"]
        else:
            lines.append(shifted(expand(included, depth + 1), int(shift or 0)).rstrip("\n"))
    return "\n".join(lines) + "\n"


def shifted(markdown: str, levels: int) -> str:
    """markdown with every heading outside fenced code moved levels deeper, at most to h6."""
    if levels == 0:
        return markdown
    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading is None:
            lines.append(line)
            continue
        depth = min(len(heading.group(1)) + levels, 6)
        lines.append("#" * depth + line[len(heading.group(1)) :])
    return "\n".join(lines) + "\n"


def wrap_code(markdown: str, width: int = CODE_WIDTH) -> str:
    """markdown with every fenced code line longer than width folded onto indented lines.

    Folding only inserts line breaks and the CONTINUATION indent, so every character of the
    original line is kept in order; text outside fenced code is left alone.
    """
    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
            lines.append(line)
            continue
        if not fenced or len(line) <= width:
            lines.append(line)
            continue
        lines.append(line[:width])
        rest = line[width:]
        step = width - len(CONTINUATION)
        while rest:
            lines.append(CONTINUATION + rest[:step])
            rest = rest[step:]
    return "\n".join(lines) + "\n"


def split_wide_tables(markdown: str, max_columns: int = MAX_COLUMNS) -> str:
    """markdown with each table wider than max_columns cut into tables that fit a page.

    Every piece repeats the first column, which names the row, followed by the next
    max_columns - 1 columns in order, so no cell is changed, dropped or reordered.
    """
    lines = markdown.splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        if not _is_row(lines[index]):
            out.append(lines[index])
            index += 1
            continue
        end = index
        while end < len(lines) and _is_row(lines[end]):
            end += 1
        rows = [_cells(line) for line in lines[index:end]]
        width = len(rows[0])
        if width <= max_columns:
            out += lines[index:end]
        else:
            step = max_columns - 1
            for start in range(1, width, step):
                columns = [0, *range(start, min(start + step, width))]
                out += ["| " + " | ".join(row[c] for c in columns) + " |" for row in rows]
                out.append("")
        index = end
    return "\n".join(out) + "\n"


def _is_row(line: str) -> bool:
    """Whether line is a Markdown table row."""
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1


def _cells(line: str) -> list[str]:
    """The cells of a Markdown table row, trimmed."""
    return [cell.strip() for cell in line.strip()[1:-1].split("|")]


def render(markdown: str, out: Path) -> Path:
    """Write markdown as a PDF at out, with a bookmark outline of its first three levels.

    Tables too wide for a portrait page are split by split_wide_tables and long code lines
    folded by wrap_code first, so nothing runs off the page.
    """
    pdf = MarkdownPdf(toc_level=3)
    pdf.meta = {**MarkdownPdf.meta, "title": TITLE, "author": AUTHOR}
    section = Section(wrap_code(split_wide_tables(markdown)), toc=True, root=str(REPORT_DIR))
    pdf.add_section(section, user_css=STYLE)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(out)
    return out


def build(source: Path = SOURCE, out_dir: Path = REPORT_DIR) -> Path:
    """Expand source and render it as out_dir/PDF_NAME, the file name the course requires."""
    return render(expand(source), out_dir / PDF_NAME)


def main(args: list[str]) -> int:
    """Build the report, into the directory given as the only argument or next to its source."""
    out_dir = Path(args[0]) if args else REPORT_DIR
    print(f"wrote {build(SOURCE, out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(argv[1:]))
