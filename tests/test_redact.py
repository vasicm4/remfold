"""Secrets are masked before a session step is stored, and `forget --secrets`
masks those stored earlier. The secrets here are made up, and put together at
run time so that secret scanners don't flag this file."""

import json
import time
from pathlib import Path

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold import claude_hooks
from remfold.cli import main
from remfold.config import Settings
from remfold.core.cache import DiskCache
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeEmbedder
from remfold.core.files import FileStore
from remfold.core.redact import SECRET_MARKER, SecretRedactor
from remfold.core.search import Searcher
from remfold.forget import forget, report_text
from remfold.plugins import MemoryPlugin
from remfold.sdk.client import Remfold
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.test_dream_cli import cli_env  # noqa: F401  (a fixture)
from tests.test_forget import dump

NS = "u1"
B62 = "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0"
GITHUB = "ghp" + "_" + B62[:36]
PEM_BODY = "\n".join([("MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" * 2)] * 3 + ["Zm9vYmFy=="])
BEGIN, END = ("-----" + word + " RSA PRIVATE" + " KEY-----" for word in ("BEGIN", "END"))
PEM = f"{BEGIN}\n{PEM_BODY}\n{END}"

TOKENS = [
    "sk" + "-" + B62,
    "sk" + "-ant-api03-" + B62,
    "sk" + "-proj-" + B62,
    GITHUB,
    "github" + "_pat_" + B62,
    "glpat" + "-" + B62[:20],
    "xoxb" + "-1234567890-" + B62[:24],
    "AKIA" + "IOSFODNN7EXAMPLE",
    "AIza" + B62[:35],
    "hf" + "_" + B62[:34],
    "pypi" + "-" + B62 + B62,
    "npm" + "_" + B62[:36],
    "sk" + "_live_" + B62[:24],
    "eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0In0" + "." + B62,
    PEM,
]


def redact(text: str) -> str:
    return SecretRedactor().text(text)


@pytest.mark.parametrize("token", TOKENS, ids=lambda t: t[:9])
def test_known_key_formats(token: str) -> None:
    assert redact(f"use {token} for it") == f"use {SECRET_MARKER} for it"
    # As a tool call logs it: JSON, here with JSON inside, after a line break.
    for text in (json.dumps({"x": f"a\n{token}"}), json.dumps(json.dumps({"x": f"a\n{token}"}))):
        assert SECRET_MARKER in redact(text)
        assert B62[:16] not in redact(text) and "MIIE" not in redact(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("MISTRAL_API_KEY=abcDEF123", "MISTRAL_API_KEY=[redacted]"),
        ("export STRIPE_KEY='abcdef12'", "export STRIPE_KEY='[redacted]'"),
        ("PASSWORD=hunter\nUSER=bob", "PASSWORD=[redacted]\nUSER=bob"),
        ("     3\tDB_PASSWORD=p&ss,w0rd", "     3\tDB_PASSWORD=[redacted]"),
        # Several in a row, and none hides the next.
        (
            "/o?access_token=abc123def&refresh_token=zyx98wvu",
            "/o?access_token=[redacted]&refresh_token=[redacted]",
        ),
        ("/o?token=$T&api_key=abc123def", "/o?token=$T&api_key=[redacted]"),
        (
            "Server=db;Password=abc123def;AccountKey=zyx98wvu==;",
            "Server=db;Password=[redacted];AccountKey=[redacted];",
        ),
        (
            "--env API_KEY=abc123,REGION=us-east1",
            "--env API_KEY=[redacted],REGION=us-east1",
        ),
        # Special characters.
        ("DB_PASSWORD=$ecr3tPa55", "DB_PASSWORD=[redacted]"),
        ("DB_PASSWORD=Xy7(kL9mm", "DB_PASSWORD=[redacted]"),
        ('{"password": "%Kd92jsQ!"}', '{"password": "[redacted]"}'),
        ('{"password": "correct horse battery 9"}', '{"password": "[redacted]"}'),
        ("password: Ab1x)yz&9kk;Q", "password: [redacted]"),
        ("postgresql://bob:p@ss9word@db/app", "postgresql://bob:[redacted]@db/app"),
        ("postgresql://bob:%24ecr3t@db/app", "postgresql://bob:[redacted]@db/app"),
        # Other ways to write it.
        ("mysql --password 'hunter22'", "mysql --password '[redacted]'"),
        ('["--token", "abc123def"]', '["--token", "[redacted]"]'),
        ('environ["OPENAI_API_KEY"] = "abc123def"', 'environ["OPENAI_API_KEY"] = "[redacted]"'),
        ('api_key: str = "abc123def456"', 'api_key: str = "[redacted]"'),
        ("define('DB_PASSWORD', 'hunter22')", "define('DB_PASSWORD', '[redacted]')"),
        ("- name: DB_PASSWORD\n  value: hunter22", "- name: DB_PASSWORD\n  value: [redacted]"),
        ("DB_PASS=hunter22 MYSQL_PWD=hunter22", "DB_PASS=[redacted] MYSQL_PWD=[redacted]"),
        ("POSTGRES_PASSWORD: correcthorse", "POSTGRES_PASSWORD: [redacted]"),
        ('{"api_key": "abcdef", "user": "bob"}', '{"api_key": "[redacted]", "user": "bob"}'),
        ('{"password":"","user":"bob"}', '{"password":"","user":"bob"}'),
        (r"{\"clientSecret\": \"abcdef\"}", r"{\"clientSecret\": \"[redacted]\"}"),
        ("password: hunter22", "password: [redacted]"),
        ("db_password = 'correct'", "db_password = '[redacted]'"),
        ("GET /x?access_token=abc123def&page=2", "GET /x?access_token=[redacted]&page=2"),
        ("tool --token abc123def --verbose", "tool --token [redacted] --verbose"),
        ("tool --password=hunter22", "tool --password=[redacted]"),
        ("Authorization: Bearer abcdefgh12345678", "Authorization: Bearer [redacted]"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZDE=", "Authorization: Basic [redacted]"),
        ("postgresql://bob:s3cret@db:5432/app", "postgresql://bob:[redacted]@db:5432/app"),
    ],
)
def test_assigned_secrets_keep_their_name(text: str, expected: str) -> None:
    assert redact(text) == expected
    assert redact(json.dumps({"x": f"a\n{text}"})).count(SECRET_MARKER) == expected.count(
        SECRET_MARKER
    )


@pytest.mark.parametrize(
    "text",
    [
        "MAX_TOKENS=4000 and max_tokens: 4000",
        "token = get_token()",
        "def login(user: str, password: str) -> None:",
        "client = Client(api_key=os.environ['API_KEY'])",
        "const key = process.env.API_KEY; apiKey: process.env.API_KEY2",
        "API_KEY=$OTHER_KEY1 PASSWORD=${DB_PASSWORD1}",
        "API_KEY=<your-key-1> TOKEN={{ token1 }}",
        "Set the password: required for login",
        "PRIMARY_KEY=user_id_1",
        "USE_TOKEN=true",
        "a tokenizer=gpt2model and the secret of good code",
        "class='sk-loading-spinner-animation-wrapper'",
        "http://localhost:8080/path@home and git@github.com:me/repo.git",
        "commit 2f8a547b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f",
        "the bearer of this understanding-of-things",
        '{"token": "Hello", "logprob": -0.12} "input_token": "NextToken"',
        "const STORAGE_KEY = 'cart-items'; // Unexpected token: 'export'",
        "private_key: ~/.ssh/id_ed25519 and SSH_KEY=/home/me/.ssh/id_rsa",
        "token = response2.access_token",
        'connect(password="password", api_key="MY_API_KEY")',
        "login(user=user,password=password,timeout=30)",
        "http://localhost:3000?email=bob@example.com",
        'grep -n "-----BEGIN" certs/ # looks for keys, then prints the whole line',
    ],
)
def test_lookalikes_are_left_alone(text: str) -> None:
    assert redact(text) == text


def test_private_keys_that_were_numbered_or_cut() -> None:
    lines = PEM.split("\n")
    numbered = "\n".join(f"{i:>6}\t{line}" for i, line in enumerate(lines, 1))
    assert "MIIE" not in redact(numbered) and "Zm9v" not in redact(numbered)
    cut = "\n".join(lines[:3]) + "\n\nThen we went home."
    assert redact(cut) == f"{SECRET_MARKER}\n\nThen we went home."


@pytest.mark.parametrize("prefix", ["# ", "| ", "-", "k.pem:", '"'])
def test_private_keys_with_a_mark_before_each_line(prefix: str) -> None:
    text = "\n".join(prefix + line for line in PEM.split("\n"))
    assert redact(text) == prefix + SECRET_MARKER


@pytest.mark.parametrize("value", ['Tr0ub"dor&3x', "a\\b1c2d3e4", "it's4secret", 'x9z8"'])
def test_json_stays_json(value: str) -> None:
    data = {"password": value, "user": "bob"}
    clean = {"password": SECRET_MARKER, "user": "bob"}
    assert json.loads(redact(json.dumps(data))) == clean
    assert json.loads(json.loads(redact(json.dumps(json.dumps(data))))) == clean
    header = json.dumps({"k": f"{BEGIN}\nNote: a header", "user": "bob"})
    assert redact(header) == header


def test_a_line_of_an_env_file_may_hold_a_quote() -> None:
    assert redact('A=1\nDB_PASSWORD=ab"cd9912xx\nB=2') == "A=1\nDB_PASSWORD=[redacted]\nB=2"
    assert redact("DB_PASSWORD=ab\\cd9912xx") == "DB_PASSWORD=[redacted]"


def test_a_key_after_a_colour_code_or_an_escape() -> None:
    assert redact(f"\x1b[32m{GITHUB}\x1b[0m") == f"\x1b[32m{SECRET_MARKER}\x1b[0m"
    assert "abc123" not in redact(r"?a=1\u0026access_token=abc123def")


def test_metadata_is_masked_by_its_keys() -> None:
    given = {"password": "hunter22", "env": {"DB_PASSWORD": "hunter22"}, "n": {1: ("a", GITHUB)}}
    assert SecretRedactor().json(given) == {
        "password": SECRET_MARKER,
        "env": {"DB_PASSWORD": SECRET_MARKER},
        "n": {1: ["a", SECRET_MARKER]},
    }


def test_redacting_twice_changes_nothing() -> None:
    text = "\n".join([*TOKENS, "PASSWORD=abc" + GITHUB, "a://b:c1@d", "Bearer " + B62])
    once = redact(text)
    assert redact(once) == once
    assert not SecretRedactor().found_in(once)


@pytest.mark.parametrize(
    "unit",
    ["a", "A_", "-", "=", "a-", "sk-", "password", "KEY=", "eyJ", "\\n", '\\"', "://", "a:", "1\t",
     "token: ", "-----BEGIN PRIVATE KEY-----\n", "bearer "],
)  # fmt: skip
def test_long_steps_are_quick(unit: str) -> None:
    text = (unit * 100_000)[:100_000]
    start = time.perf_counter()
    redact(text)
    assert time.perf_counter() - start < 2


# ---------------------------------------------------------------- storage


async def test_no_secret_reaches_the_database(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode(NS, {"note": GITHUB})
    await store.append_step(ep.id, "tool_result", f"GH={GITHUB} for deploys", {"x": GITHUB})
    await store.close_episode(ep.id, summary=f"used {GITHUB}")
    await store.log_episode(NS, [("user", GITHUB, {"x": GITHUB})], {"y": GITHUB}, summary=GITHUB)
    assert "ghp_" not in await dump(pool)
    await EmbeddingWorker(pool, FakeEmbedder(DIM)).drain()
    [hit, *_] = await Searcher(pool, FakeEmbedder(DIM)).search(NS, "deploys")
    assert hit.content == f"GH={SECRET_MARKER} for deploys"


async def test_metadata_that_postgres_cannot_hold(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode(NS)
    step = await store.append_step(
        ep.id, "tool_call", "x", {"nul": "a\0b", "half": "\ud83d", "nan": float("nan"), "n": {1: 2}}
    )
    assert step.metadata == {"nul": "a\ufffdb", "half": "\ufffd", "nan": "nan", "n": {"1": 2}}


async def test_a_key_at_the_length_limit(pool: AsyncConnectionPool) -> None:
    plugin = MemoryPlugin(NS, episodes=EpisodeStore(pool), files=FileStore(pool), max_step_chars=60)
    await plugin.on_step("user", "x " * 20 + GITHUB)
    assert "ghp_" not in await dump(pool)


async def test_it_can_be_turned_off(pool: AsyncConnectionPool) -> None:
    settings = Settings(_env_file=None, cache_dir=None, redact_secrets=False)
    memory = Remfold(pool, FakeEmbedder(DIM), run_worker=False, settings=settings)
    await memory.episodes.log_episode(NS, [("user", GITHUB, None)])
    assert GITHUB in await dump(pool)
    assert Remfold(
        pool, FakeEmbedder(DIM), run_worker=False, settings=Settings(_env_file=None)
    ).episodes.redact_secrets


async def test_the_session_end_hook_masks_too(
    pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def connect() -> Remfold:
        return Remfold(pool, FakeEmbedder(DIM), run_worker=False, settings=Settings(_env_file=None))

    monkeypatch.setattr(claude_hooks, "_connect", connect)
    lines = [json.dumps({"type": "user", "message": {"content": f"key {GITHUB}"}})]
    assert await claude_hooks.session_end(NS, {"session_id": "s1"}, lines) == 1
    assert "ghp_" not in await dump(pool)


# ---------------------------------------------------------------- forget --secrets


async def test_forget_secrets_masks_what_was_stored_before(pool: AsyncConnectionPool) -> None:
    files, old = FileStore(pool), EpisodeStore(pool, redact_secrets=False)
    await old.log_episode(NS, [("user", f"key {GITHUB}", None)], {"claude_session_id": "s"})
    await old.log_episode("other", [("user", "PASSWORD=theirs", None)])
    await files.add(NS, "notes/keys.md", f"- API_KEY={B62}", reason="asked to")

    preview = await forget(files, NS, secrets=True)
    assert preview.found and preview.steps == 1 and preview.files == ["notes/keys.md"]
    assert preview.secrets["GitHub token"] == 1 and preview.secrets["API_KEY"] >= 1
    assert GITHUB in await dump(pool)

    await forget(files, NS, secrets=True, dry_run=False)
    after = await dump(pool)
    assert GITHUB not in after and B62 not in after
    assert "PASSWORD=theirs" in after  # another namespace
    assert (await files.read(NS, "notes/keys.md")).content == f"- API_KEY={SECRET_MARKER}\n"
    again = await forget(files, NS, secrets=True)
    assert not again.found and not again.secrets


async def test_forget_secrets_does_not_print_them(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await files.add(NS, f"keys/{GITHUB.lower()}.md", f"- {GITHUB}", reason="r")
    await files.add(NS, f"keys/{GITHUB}.md", f"- {GITHUB}", reason="r")
    text = report_text(await forget(files, NS, secrets=True))
    assert GITHUB not in text and "keys/[redacted].md" in text


def test_cli_forget_secrets(cli_env, tmp_path: Path, capsys, monkeypatch) -> None:  # noqa: F811, ANN001
    import asyncio

    from remfold.config import get_settings
    from remfold.core.db import open_pool

    async def log() -> None:
        pool = await open_pool(get_settings().database_url)
        store = EpisodeStore(pool, redact_secrets=False)
        await store.log_episode(get_settings().namespace, [("user", GITHUB, None)])
        await pool.close()

    monkeypatch.setenv("REMFOLD_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()
    cache = DiskCache(tmp_path / "cache")
    cache.set("k1", {"text": f"it is {GITHUB}"})
    cache.set("k2", {"text": "nothing here"})
    cache.close()
    asyncio.run(log())
    assert main(["forget", "--secrets"]) == 0
    out = capsys.readouterr().out
    assert "GitHub token: 2" in out and "1 cached model reply" in out and "--yes" in out
    assert GITHUB not in out
    assert main(["forget", "--secrets", "--yes"]) == 0
    assert main(["forget", "--secrets"]) == 0
    assert "Nothing to forget" in capsys.readouterr().out
