from remfold.core.chunking import Chunk, chunk_markdown

DOC = """\
# Preferences

- Never write scripts in /tmp; use ./scratch.
- Prefer dark mode
  in every dashboard.

Plain paragraph line one
and line two.

```sql
SELECT 1;

SELECT 2;
```
1. numbered item
"""


def test_markdown_structure_becomes_chunks() -> None:
    assert chunk_markdown(DOC) == [
        Chunk(1, 1, "# Preferences"),
        Chunk(3, 3, "- Never write scripts in /tmp; use ./scratch."),
        Chunk(4, 5, "- Prefer dark mode\n  in every dashboard."),
        Chunk(7, 8, "Plain paragraph line one\nand line two."),
        Chunk(10, 14, "```sql\nSELECT 1;\n\nSELECT 2;\n```"),
        Chunk(15, 15, "1. numbered item"),
    ]


def test_empty_and_blank_content_has_no_chunks() -> None:
    assert chunk_markdown("") == []
    assert chunk_markdown("\n \n\t\n") == []
    assert chunk_markdown("---\n\n***") == []


def test_long_blocks_split_at_line_boundaries() -> None:
    lines = [f"line {i:02d} " + "x" * 40 for i in range(10)]
    chunks = chunk_markdown("\n".join(lines), max_chars=150)
    assert [(c.line_start, c.line_end) for c in chunks] == [(1, 3), (4, 6), (7, 9), (10, 10)]
    assert "\n".join(c.text for c in chunks) == "\n".join(lines)


def test_single_overlong_line_stays_whole() -> None:
    [chunk] = chunk_markdown("y" * 5000, max_chars=100)
    assert (chunk.line_start, chunk.line_end, len(chunk.text)) == (1, 1, 5000)


def test_unclosed_fence_runs_to_the_end() -> None:
    chunks = chunk_markdown("intro\n\n```\n# not a heading\n- not an item")
    assert chunks[-1] == Chunk(3, 5, "```\n# not a heading\n- not an item")


def test_inline_code_on_its_own_line_is_not_a_fence() -> None:
    chunks = chunk_markdown("# Setup\n\n```uv sync```\n\n- one\n- two\n")
    assert [c.text for c in chunks] == ["# Setup", "```uv sync```", "- one", "- two"]


def test_a_fence_closes_only_at_a_matching_fence() -> None:
    block = "````md\n```sh\nx\n```\n- inside\n````"
    assert [c.text for c in chunk_markdown(f"{block}\n- after\n")] == [block, "- after"]
    block = "~~~\n~~~ not a closing line\n- inside\n~~~~"
    assert [c.text for c in chunk_markdown(f"{block}\n- after\n")] == [block, "- after"]
