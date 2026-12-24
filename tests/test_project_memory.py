"""Memory files that belong to one project: how dreams fill them, and which a session gets."""

import io
import json
from pathlib import Path

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.files import FileStore
from remfold.dream.consolidate import confined
from remfold.dream.context import load_prompt
from remfold.dream.extract import ProjectFinding
from remfold.dream.ops import MergeOp, SplitOp
from remfold.dream.pipeline import PROMPT_VERSION, Dreamer
from remfold.dream.review import approve
from remfold.dream.write import findings_to_ops
from remfold.plugins import MemoryPlugin, build_memory_prompt, render_memory_prompt
from remfold.projects import main_file, owner, project_of, project_slug, slug_of_path
from remfold.sdk.client import Remfold
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.test_dream_pipeline import finding

NS = "u1"
NOTHING = '{"findings": []}'


@pytest.fixture(autouse=True)
def code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with two repositories, and one folder that is none."""
    monkeypatch.setenv("HOME", str(tmp_path))
    for repo in ("My Shop", "blog"):
        (tmp_path / "code" / repo / ".git").mkdir(parents=True)
    (tmp_path / "code" / "downloads").mkdir()
    project_of.cache_clear()
    yield tmp_path / "code"
    project_of.cache_clear()


async def log(pool: AsyncConnectionPool, cwd: object, *said: str) -> None:
    episodes = EpisodeStore(pool)
    episode = await episodes.open_episode(NS, {"cwd": cwd} if cwd else {})
    for text in said:
        await episodes.append_step(episode.id, "user", text)
    await episodes.close_episode(episode.id)


async def write(pool: AsyncConnectionPool, **files: str) -> FileStore:
    store = FileStore(pool)
    for name, text in files.items():
        await store.add(NS, name.replace("__", "/") + ".md", text, reason="seed")
    return store


def found(statement: str, file: str, holds: str = "here", **kw: object) -> dict[str, object]:
    return finding(statement=statement, file=file, **kw).model_dump() | {"holds": holds}


# ---------------------------------------------------------------- names


def test_the_name_of_a_project(code: Path) -> None:
    assert project_slug(str(code / "My Shop" / "src")) == "my-shop"
    for none in (code, code / "downloads", code.parent, "/", "", None, 3):
        assert project_slug(none if none in (None, 3) else str(none)) is None
    bare = code / "api.git"
    (code / "api" / "main").mkdir(parents=True)
    (code / "api" / "main" / ".git").write_text(f"gitdir: {bare}/worktrees/main\n")
    assert project_slug(str(code / "api" / "main")) == "api"


@pytest.mark.parametrize(
    ("path", "slug"),
    [
        ("projects/my-shop.md", "my-shop"),
        ("projects/My_Shop.md", "my-shop"),
        ("projects/my-shop/testing.md", "my-shop"),
        ("projects/my-shop-web.md", "my-shop-web"),
        ("projects/release-1.2.md", "release-1-2"),
        ("preferences/my-shop.md", None),
        ("projects", None),
        ("projects/-.md", None),
    ],
)
def test_the_project_of_a_file(path: str, slug: str | None) -> None:
    assert slug_of_path(path) == slug
    assert owner(path, {"my-shop"}) == ("my-shop" if slug == "my-shop" else None)


def test_the_main_file_is_the_one_there_is() -> None:
    paths = ["projects/my-shop/a.md", "projects/My_Shop.md"]
    assert main_file("my-shop", paths) == "projects/My_Shop.md"
    assert main_file("my-shop", paths[:1]) == "projects/my-shop.md"


# ---------------------------------------------------------------- dreams


async def test_the_dream_is_told_the_project_of_each_session(
    pool: AsyncConnectionPool, code: Path
) -> None:
    await write(pool, projects__blog="- blog uses pnpm")
    await log(pool, str(code / "blog"))  # nothing said, but now it is known as a project
    await log(pool, str(code / "My Shop" / "src"), "use pnpm")
    await log(pool, str(code / "downloads"), "sort these")
    rule = found("Use pnpm", "preferences/tools.md")
    chat = FakeChat([json.dumps({"findings": [rule]}), NOTHING, '{"ops": []}'])
    report = await Dreamer(pool, chat).dream(NS)

    (shop_system, shop), (other_system, other), (tidy, tidied) = (
        [m["content"] for m in call] for call in chat.calls
    )
    assert ", in the project my-shop\nuser: use pnpm" in shop
    assert "Projects. This session ran in a project" in shop_system
    # What is known of one project is not known of another, or outside them.
    for seen in (shop, other):
        assert "blog uses pnpm" not in seen and "not shown here):\n- projects/blog.md" in seen
    assert "in the project" not in other and "Use pnpm" not in other
    assert other_system == load_prompt("extract_v3").rstrip("\n") + load_prompt("extract_user_v1")
    assert shop_system.startswith(other_system.rstrip("\n"))
    assert "about one project, my-shop" in tidy and "projects/my-shop/testing.md" in tidy
    assert "blog" not in tidied
    assert report.run.prompt_version == f"{PROMPT_VERSION}+projects_v2"
    # The rule only holds here, so it went in the project's file after all.
    [shop_file] = [f for f in await FileStore(pool).list_files(NS) if "blog" not in f.path]
    assert (shop_file.path, shop_file.content) == (
        "projects/my-shop.md", "# My shop\n\n- Use pnpm\n"
    )  # fmt: skip


async def test_a_session_that_names_another_project_sees_its_file(
    pool: AsyncConnectionPool, code: Path
) -> None:
    await write(pool, projects__my_shop="- my-shop is on Heroku", preferences__style="- Be brief")
    await log(pool, str(code / "My Shop"), "hi")
    await log(pool, str(code / "blog"), "the MY SHOP moved to Fly")
    await log(pool, str(code / "blog"), "my shopping list")
    async with pool.connection() as conn:  # a listing of folders is not somebody naming it
        await conn.execute(
            "INSERT INTO steps (episode_id, seq, namespace, role, content) SELECT id, 1, %s, "
            "'tool_result', 'blog my-shop' FROM episodes ORDER BY started_at DESC LIMIT 1",
            (NS,),
        )
    chat = FakeChat([NOTHING] * 3)
    await Dreamer(pool, chat).dream(NS)
    own, named, not_named = (call[1]["content"] for call in chat.calls)
    assert "is on Heroku" in own and "is on Heroku" in named and "Heroku" not in not_named
    assert all("- Be brief" in seen for seen in (own, named, not_named))


@pytest.mark.parametrize(
    ("file", "holds", "kind", "where"),
    [
        ("preferences/tools.md", "here", "preference", "projects/shop.md"),
        ("workflows/deploy", "HERE ", "workflow", "projects/shop.md"),
        ("preferences/tools.md", "no idea", "preference", "projects/shop.md"),
        ("projects/shop-testing.md", "here", "fact", "projects/shop.md"),
        ("projects/shop/testing.md", "here", "fact", "projects/shop/testing.md"),
        ("projects/falcon.md", "here", "fact", "projects/falcon.md"),  # there is one
        ("projects/falcon", "here", "fact", "projects/falcon"),
        ("projects/heron.md", "here", "fact", "projects/shop.md"),
        ("projects/blog.md", "here", "fact", "projects/blog.md"),  # a project, with no file yet
        ("people/ana.md", "here", "fact", "people/ana.md"),
        ("preferences/style.md", "everywhere", "preference", "preferences/style.md"),
        ("projects/shop.md", "everywhere", "preference", "preferences/general.md"),
        ("projects/shop.md", "everywhere", "fact", "projects/shop.md"),
    ],
)
def test_where_a_finding_goes(file: str, holds: str, kind: str, where: str) -> None:
    one = ProjectFinding.model_validate(found("x", file, holds, kind=kind))
    assert one.placed("projects/shop.md", {"shop", "blog"}, ["projects/falcon.md"]).file == where


@pytest.mark.parametrize(
    ("answers", "general", "project"),
    [
        # Not what the user wants, whatever extraction said: an exception.
        (["this project"], "- Indent with tabs", "# My shop\n\n- shop has 2 spaces"),
        # The user did change the rule. It is written as the check has it.
        (["All projects "], "- shop has 2 spaces", None),
        (["perhaps"], "- Indent with tabs", "# My shop\n\n- shop has 2 spaces"),
        # No usable answer: the rule stays.
        ([None, None], "- Indent with tabs", "# My shop\n\n- It has tabs"),
    ],
)
async def test_a_session_in_a_project_seldom_changes_a_preference(
    pool: AsyncConnectionPool, code: Path, answers: list, general: str, project: str | None
) -> None:
    files = await write(pool, preferences__coding="- Indent with tabs")
    await log(pool, str(code / "My Shop"), "2 spaces, please")
    wrong = found("It has tabs", "/preferences/coding.md", "everywhere", kind="correction",
                  replaces="- Indent with tabs")  # fmt: skip
    answer = {"quote": "2 spaces, please", "rule": "shop has 2 spaces"}
    checks = [json.dumps(answer | {"applies_to": a}) if a else "?" for a in answers]
    chat = FakeChat([json.dumps({"findings": [wrong]}), *checks, '{"ops": []}'])
    report = await Dreamer(pool, chat).dream(NS)
    assert report.run.status == "succeeded" and report.run.error is None
    after = {f.path: f.content.strip() for f in await files.list_files(NS)}
    assert after.get("preferences/coding.md") == general
    assert after.get("projects/my-shop.md") == project
    asked = chat.calls[1][1]["content"]
    assert "- Indent with tabs" in asked and "2 spaces, please" in asked
    assert "### Session" not in asked  # its ID changed the answer of a small model


async def test_only_a_change_of_a_general_rule_is_asked_about(
    pool: AsyncConnectionPool, code: Path
) -> None:
    await write(pool, preferences__coding="- Indent with tabs", people__ana="- Ana leads design")
    await log(pool, str(code / "blog"), "hi")
    findings = [
        found("blog has spaces", "preferences/coding.md", "here", replaces="- Indent with tabs"),
        found("Be brief", "preferences/style.md", "everywhere"),
        found("Ana left", "people/ana.md", "everywhere", replaces="- Ana leads design"),
    ]
    chat = FakeChat([json.dumps({"findings": findings}), '{"ops": []}', '{"ops": []}'])
    report = await Dreamer(pool, chat).dream(NS)
    assert report.run.status == "succeeded" and report.run.error is None
    assert not any("<saved_rule>" in call[1]["content"] for call in chat.calls)


async def test_each_project_is_tidied_on_its_own(pool: AsyncConnectionPool, code: Path) -> None:
    files = await write(
        pool,
        preferences__coding="- Use tabs",
        projects__blog="- Use npm",
        projects__my_shop="- Use pnpm\n- Uses pnpm",
    )
    await log(pool, str(code / "My Shop"), "hi")
    await log(pool, str(code / "blog"), "lint with ruff")
    fact = found("Lint with ruff", "preferences/lint.md")
    away = {"op": "update", "path": "projects/my_shop.md", "old_text": "- Use pnpm",
            "new_text": "- Use npm", "reason": "they differ"}  # fmt: skip
    chat = FakeChat([NOTHING, json.dumps({"findings": [fact]}), json.dumps({"ops": [away]})])
    report = await Dreamer(pool, chat).dream(NS)
    assert report.run.status == "succeeded" and report.run.error is None
    assert len(chat.calls) == 3  # only the project that changed
    assert "Use npm" in chat.calls[2][1]["content"] and "pnpm" not in chat.calls[2][1]["content"]
    assert (await files.read(NS, "projects/my_shop.md")).content == "- Use pnpm\n- Uses pnpm\n"

    # When asked for, all of them, and what is of no project.
    split = {"op": "split", "source": "projects/my_shop.md", "reason": "r", "parts": [
        {"path": "projects/my_shop.md", "content": "- Use pnpm"},
        {"path": "projects/my-shop-more.md", "content": "- Uses pnpm"}]}  # fmt: skip
    chat = FakeChat(['{"ops": []}', '{"ops": []}', json.dumps({"ops": [split]})])
    await Dreamer(pool, chat).dream(NS, consolidate=True)
    shown = [call[1]["content"] for call in chat.calls]
    assert ["Use tabs" in s for s in shown] == [True, False, False]
    assert ["Use npm" in s for s in shown] == [False, True, False]
    # The new file stays in the project.
    assert (await files.read(NS, "projects/my_shop/my-shop-more.md")).content == "- Uses pnpm\n"


def test_operations_stay_in_their_project() -> None:
    def paths(*parts: str, source: str = "projects/shop.md", project: str | None = "shop"):  # noqa: ANN202
        made = [{"path": p, "content": "x"} for p in parts]
        op = SplitOp.model_validate({"op": "split", "source": source, "reason": "r", "parts": made})
        out = confined(op, project, "projects/shop", {"shop", "blog"})
        return out and [p.path for p in out.parts]

    assert paths("/projects/shop.md", "projects/shop-api.md") == [
        "projects/shop.md",
        "projects/shop/shop-api.md",
    ]
    assert paths("workflows/api.md", "projects/api.md") is None  # both would be shop/api.md
    assert paths("a.md", "b.md", source="projects/blog.md") is None
    assert paths("a.md", "projects/shop.md", source="c.md", project=None) is None
    assert paths("a.md", "b.md", source="c.md", project=None) == ["a.md", "b.md"]
    merge = MergeOp(op="merge", sources=["projects/shop.md", "projects/blog.md"],
                    target="projects/shop.md", content="x", reason="r")  # fmt: skip
    assert confined(merge, "shop", "projects/shop", {"shop", "blog"}) is None


async def test_a_dream_in_projects_can_be_reviewed(pool: AsyncConnectionPool, code: Path) -> None:
    await log(pool, str(code / "blog"), "lint with ruff")
    fact = json.dumps({"findings": [found("Lint with ruff", "preferences/lint.md")]})
    report = await Dreamer(pool, FakeChat([fact, '{"ops": []}']), review=True).dream(NS)
    assert [c.path for c in report.changes] == ["projects/blog.md"]
    await approve(FileStore(pool), NS)
    assert (await FileStore(pool).read(NS, "projects/blog.md")).content.endswith("ruff\n")


async def test_without_projects_the_prompts_are_those_of_the_benchmark(
    pool: AsyncConnectionPool,
) -> None:
    await write(pool, projects__falcon="- Falcon is a project")
    await log(pool, None, "Caroline: hello", "Melanie: Hey Caroline! How are you?")
    fact = found("Falcon ships in May", "projects/falcon.md")
    chat = FakeChat([json.dumps({"findings": [fact, fact | {"statement": "It is late"}]}),
                     '{"ops": []}'])  # fmt: skip
    report = await Dreamer(pool, chat).dream(NS)
    assert chat.calls[0][0]["content"] == load_prompt("extract_v3")
    assert "about one project" not in chat.calls[1][0]["content"]
    assert report.run.prompt_version == PROMPT_VERSION
    assert await build_memory_prompt(FileStore(pool), NS) == render_memory_prompt(
        await FileStore(pool).index(NS),
        [(f.path, f.content) for f in await FileStore(pool).list_files(NS)],
    )


async def test_a_finding_does_not_change_what_holds_elsewhere(pool: AsyncConnectionPool) -> None:
    files = await write(
        pool,
        preferences__coding="- Use spaces",
        projects__blog="- Use npm",
        projects__shop__testing="- Run make test",
    )
    memory, projects = await files.list_files(NS), {"shop", "blog"}

    def op(file: str, replaces: str, known: set[str] = projects) -> tuple[str, str]:
        [one] = findings_to_ops([finding(file=file, replaces=replaces)], memory, known)
        return one.op, one.path

    assert op("projects/shop.md", "- Use npm") == ("add", "projects/shop.md")
    assert op("projects/shop.md", "- Use spaces") == ("add", "projects/shop.md")
    assert op("preferences/coding.md", "- Use npm") == ("add", "preferences/coding.md")
    # Within a project, and from a session about another one, it does.
    assert op("projects/shop.md", "- Run make test") == ("update", "projects/shop/testing.md")
    assert op("projects/blog.md", "- Use npm") == ("update", "projects/blog.md")
    # And as before where no sessions ran in a project.
    assert op("projects/shop.md", "- Use npm", set()) == ("update", "projects/blog.md")


# ---------------------------------------------------------------- the session prompt


async def test_a_session_gets_the_files_of_its_project(
    pool: AsyncConnectionPool, code: Path
) -> None:
    files = await write(
        pool,
        people__ana="- Ana leads design",
        preferences__style="- Answer briefly",
        projects__blog="- blog uses npm",
        projects__falcon="- Falcon ships in May",
        projects__my_shop="- my-shop uses pnpm",
    )
    await log(pool, str(code / "blog"), "hi")

    def shown(prompt: str) -> list[str]:
        inlined = prompt.partition("<memory_files>")[2]
        return [line[3:] for line in inlined.splitlines() if line.startswith("## ")]

    prompt = await build_memory_prompt(files, NS, cwd=str(code / "My Shop" / "src"))
    # A project without a repository may matter anywhere; another repository's does not.
    assert shown(prompt) == [
        "preferences/style.md",
        "projects/my_shop.md",
        "people/ana.md",
        "projects/falcon.md",
    ]
    assert "in the project my_shop. Its memory file is projects/my_shop.md." in prompt
    assert "do not apply here: projects/blog.md." in prompt
    assert "- projects/blog.md: blog uses npm" in prompt and "fetch_memory: " not in prompt

    small = await build_memory_prompt(files, NS, 20, cwd=str(code / "My Shop"))
    assert shown(small) == ["preferences/style.md"]
    assert "read projects/my_shop.md with fetch_memory" in small

    nowhere = await build_memory_prompt(files, NS, cwd=str(code / "downloads"))
    assert "projects/blog.md" not in shown(nowhere) and "in the project" not in nowhere
    assert "do not apply here: projects/blog.md." in nowhere


async def test_a_new_project_is_told_where_to_save(pool: AsyncConnectionPool, code: Path) -> None:
    prompt = await build_memory_prompt(FileStore(pool), NS, cwd=str(code / "blog"))
    assert "Its memory file is projects/blog.md" in prompt
    assert "fetch_memory: " not in prompt and "other projects" not in prompt


async def test_the_sdk_takes_the_folder(pool: AsyncConnectionPool, code: Path) -> None:
    cwd = str(code / "blog")
    memory = Remfold(pool, FakeEmbedder(DIM), run_worker=False)
    assert "in the project blog" in await memory.memory_prompt(NS, cwd=cwd)
    assert "in the project" not in await memory.memory_prompt(NS)
    plugin = MemoryPlugin(NS, episodes=EpisodeStore(pool), files=FileStore(pool))
    assert "in the project blog" in (await plugin.on_session_start({"cwd": cwd})).memory_prompt


@pytest.mark.parametrize("cwd", [None, 7, "", "\0", "/gone"])
def test_the_hook_says_the_project(
    migrated_url: str, code: Path, monkeypatch: pytest.MonkeyPatch, capsys, cwd: object
) -> None:
    from remfold.cli import main
    from remfold.config import get_settings

    monkeypatch.chdir(code)
    monkeypatch.setenv("REMFOLD_DATABASE_URL", migrated_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("REMFOLD_NAMESPACE", NS)
    get_settings.cache_clear()

    def start(folder: object) -> str:
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"cwd": folder})))
        assert main(["hook", "session-start"]) == 0
        out = json.loads(capsys.readouterr().out)
        return out["hookSpecificOutput"]["additionalContext"]

    try:
        assert "in the project blog" in start(str(code / "blog"))
        assert "in the project" not in start(cwd)
    finally:
        get_settings.cache_clear()
