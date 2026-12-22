"""Replacing text wherever it is stored: the base for `remfold forget`, and the
redactor that keeps secrets out of the session log.

An agent's tool results are logged as they are, so a `cat .env` would put API
keys in the database, in search results and in the dream model's prompt.
`SecretRedactor` masks them before a step is stored.

It knows secrets by their shape: well-known key formats, and values assigned to
a name like `DB_PASSWORD` or `"api_key"`. A secret with neither (a bare word in
a sentence) is not found. Of an assignment only the value is masked, so the log
still says which setting it was.
"""

import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from typing import Any

SECRET_MARKER = "[redacted]"


class Rewriter(ABC):
    """Something that replaces parts of a text, also inside JSON values."""

    @abstractmethod
    def text(self, value: str) -> str: ...

    def json(self, value: Any, keep: frozenset[str] = frozenset()) -> Any:
        """`value` with every string rewritten, keys included, but for the
        values under the keys in `keep`."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list | tuple):
            return [self.json(v, keep) for v in value]
        if isinstance(value, dict):
            return {
                self._key(k, keep): v if k in keep else self._item(k, v, keep)
                for k, v in value.items()
            }
        return value

    def _key(self, key: Any, keep: frozenset[str]) -> Any:
        # JSON has text keys only, but metadata may come as any Python dict.
        return self.text(key) if isinstance(key, str) and key not in keep else key

    def _item(self, key: Any, value: Any, keep: frozenset[str]) -> Any:
        return self.json(value, keep)

    def found_in(self, value: Any) -> bool:
        return self.json(value) != value


# ---------------------------------------------------------------- whole tokens

# Where a token may start: not inside a word. The letter of an escape in JSON
# ('\n', '\u0026') or the end of a terminal colour code is not part of the word.
_START = (
    r"(?:(?<![A-Za-z0-9_\\-])|(?<=\\[nrt])|(?<=\\u[0-9a-fA-F]{4})"
    r"|(?<=\[m)|(?<=\[\dm)|(?<=\[\d\dm)|(?<=\[\d;\d\dm))"
)

_PEM_BEGIN = r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
_PEM = re.compile(
    rf"{_PEM_BEGIN}(?P<body>(?:(?!-----BEGIN )[\s\S]){{0,16000}}?)"
    r"-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
)
_PEM_LINE = re.compile(r"[A-Za-z0-9+/=]{30,}")
# The END line is missing when the output was cut. Between the lines: breaks,
# also escaped ones, and the line numbers or marks that a viewer puts first.
_SEP = r"(?:\s|\\+[nrt]|\d{1,6}[\t:|\u2192]|[#|>*-])"
_PEM_CUT = re.compile(
    rf"{_PEM_BEGIN}"
    rf"(?:{_SEP}*+(?:Proc-Type|DEK-Info|Version|Comment): [^\n\\\"']{{0,200}})*+"
    rf"(?:{_SEP}++[A-Za-z0-9+/=]{{16,}}+)++"
)

# Whole tokens that are secrets wherever they appear.
_TOKENS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", _PEM_CUT),
    ("JWT", re.compile(_START + r"eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]*")),
    # A digit is required: 'sk-loading-spinner-animation' is a CSS class.
    ("sk- API key", re.compile(_START + r"sk-(?=[A-Za-z_-]*\d)[\w-]{20,}")),
    ("GitHub token", re.compile(_START + r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,})")),
    ("GitLab token", re.compile(_START + r"glpat-[\w.-]{20,}")),
    ("Slack token", re.compile(_START + r"(?:xox[abeoprs]|xapp)-(?=[A-Za-z-]*\d)[\w-]{10,}")),
    ("AWS key ID", re.compile(_START + r"(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])")),
    ("Google API key", re.compile(_START + r"AIza[\w-]{35}")),
    ("Hugging Face token", re.compile(_START + r"hf_[A-Za-z0-9]{30,}")),
    ("PyPI token", re.compile(_START + r"pypi-[\w-]{50,}")),
    ("npm token", re.compile(_START + r"npm_[A-Za-z0-9]{36}")),
    ("Stripe key", re.compile(_START + r"(?:[sr]k_(?:live|test)|whsec)_[A-Za-z0-9+/=]{16,}")),
)

# ---------------------------------------------------------------- named values

# Names whose value is a secret. The name has to end there: 'max_tokens' and
# 'tokenizer' do not count. An upper-case name may be any '..._KEY'.
_NAME = (
    r"(?:[A-Za-z0-9_-]{0,60}?(?i:password|passwd|passphrase|secret|token"
    r"|(?:api|access|secret|private|account|encryption|signing|master)[_-]?key)"
    r"|[A-Z0-9_]{1,60}_(?:KEY|PASS|PWD))"
)
_NAME_ONLY = re.compile(_NAME)
# Names also used for things that are no secret: a word of a text, a page of
# results, the key of a cache. Their value has to look like a secret.
_WEAK_NAME = re.compile(r"(?i:token)$|_KEY$")
_STRONG_KEY = re.compile(
    r"(?i:(?:api|access|secret|private|account|encryption|signing|master)[_-]?key)$"
)
# '..._KEY' names that hold no secret.
_PLAIN_KEYS = re.compile(r"(?:PUBLIC|PUBLISHABLE|PRIMARY|FOREIGN|SORT|PARTITION|CACHE)_KEY$")
_ANY_QUOTE = r"\\{0,3}[\"'`]"


def _quoted(before: str) -> tuple[re.Pattern[str], ...]:
    """Patterns for a quoted value after `before`: plain, inside a JSON string,
    and inside JSON inside JSON. A quote that is part of the value has one more
    level of escapes than the closing one."""
    levels = (
        (r"(?<!\\)", r"(?:\\[^\n]|(?!(?P=q))[^\\\n])"),
        (r"(?<!\\)\\", r"(?:\\\\(?:\\\\|\\[\"'`]|[^\\\n])|[^\\\n])"),
        (r"(?<!\\)\\{3}", r"[^\\\n]"),
    )
    return tuple(
        re.compile(
            rf"(?P<keep>{before}{slash}(?P<q>[\"'`]))(?P<value>{char}{{4,2000}}?)"
            rf"(?={slash.removeprefix(chr(40) + '?<!' + chr(92) * 2 + chr(41))}(?P=q))"
        )
        for slash, char in levels
    )


# "password": "x", PASSWORD="x", environ["PASSWORD"] = "x", api_key: str = "x"
# and ("PASSWORD", "x"), which counts for upper-case names and --options only.
_QUOTED = _quoted(
    rf"{_START}(?P<name>{_NAME})(?:{_ANY_QUOTE})?\]?\s{{0,3}}"
    r"(?::\s{0,2}[A-Za-z_][\w.\[\]|]{0,30}\s{0,2}=|=>|:=|(?P<comma>,)|[:=])\s{0,3}[bfruBFRU]{0,2}"
)
_QUOTED_FLAG = _quoted(rf"(?<![\w-])(?P<name>--?{_NAME})[ \t]{{1,3}}")
# What Kubernetes and others write: name: DB_PASSWORD, value: x
_PAIR = re.compile(
    rf"(?P<keep>\bname(?:{_ANY_QUOTE})?\s{{0,3}}:\s{{0,3}}(?:{_ANY_QUOTE})?(?P<name>{_NAME})"
    rf"(?:{_ANY_QUOTE})?,?(?:\s|\\n){{1,40}}(?:{_ANY_QUOTE})?value(?:{_ANY_QUOTE})?\s{{0,3}}:"
    rf"\s{{0,3}}(?:{_ANY_QUOTE})?)(?P<value>[^\s\"'`\\]{{4,2000}})"
)
# A value without quotes ends where the next one of a list begins: a=1&b=2,
# a=1;b=2, a=1,b=2.
_BARE = r"(?P<value>(?:(?![&,;][A-Za-z_][\w.-]*=)[^\s\"'`\\]){4,2000})"
_PLAIN = re.compile(
    rf"(?P<keep>{_START}(?P<name>{_NAME})(?P<eq>[ \t]{{0,3}}[:=][ \t]{{0,3}})){_BARE}"
)
# A line of a .env file, whose value may hold quotes and backslashes.
_ENV_LINE = re.compile(
    rf"(?m:^)(?P<keep>(?:export[ ])?(?P<name>{_NAME})(?P<eq>=))"
    r"(?P<value>(?![\"'`])(?:(?![&,;][A-Za-z_][\w.-]*=)[^\s\"'`\\]|[\"'`\\](?=\w)(?!\\[nrt])){4,2000})"
)
_FLAG = re.compile(rf"(?P<keep>(?<![\w-])(?P<name>--?{_NAME})[ \t]{{1,3}}){_BARE}")

_BEARER = re.compile(
    rf"(?P<keep>{_START}(?i:bearer|(?:proxy-)?authorization(?:{_ANY_QUOTE})?\]?\s{{0,3}}[:=,]"
    rf"\s{{0,3}}(?:{_ANY_QUOTE})?(?:basic|token))\s{{1,3}})"
    r"(?=[A-Za-z._~+/=-]*\d)(?P<value>[\w.~+/=-]{16,})"
)
# Up to the last '@', since passwords hold unescaped ones. What looks like
# ':3000?email=' is a port.
_URL = re.compile(
    r"(?P<keep>://[^\s:/@\"'\\]{0,100}:)(?!\d{1,5}[?#])(?P<value>[^\s/\"'\\]{1,200})(?=@)"
)

# ---------------------------------------------------------------- what is no secret

# Values that stand for a secret: $VAR, ${VAR:-x}, $(cmd), <your key>, {{ x }},
# {x}, %s, %VAR%, ****, and what is masked already.
_PLACEHOLDER = re.compile(
    r"\$\{?(?:[A-Z_][A-Z0-9_]*|[a-z_][a-z0-9_]*|\d)\}?$|\$[({].*|<\w[^>]*>?$|\{\{.*|\{[\w.]*\}$"
    r"|%s$|%\(\w+\)s$|%\w+%$|\*+$|\[(?:redacted|forgotten)\]"
    r"|(?i:true|false|none|null|nil|undefined|x{4,}|\.{3,})$",
    re.DOTALL,
)
# Code that fetches it: get_token(), os.environ["X"], process.env.X, reply.token
_CODE = re.compile(
    r"[A-Za-z_]\w*(?:\.\w+)*[\[(](?:.*[\])])?[,;]*$"
    r"|(?:process|import|os|self|this|settings|config|env|secrets|vars|var|local|args)\."
    r"|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\.[A-Za-z_]+$",
    re.DOTALL,
)
_PATH = re.compile(
    r"(?:~|\.{1,2})/|/[a-z0-9_.-]+(?:/[\w.@-]+)+$|.*\.(?:pem|key|crt|json|ya?ml|txt|env)$"
)
_TYPE = re.compile(
    r"(?i:str|string|bytes?|any|number|int|bool|boolean|required|optional|secretstr)$"
)


def _looks_random(value: str, length: int) -> bool:
    return (
        len(value) >= length and any(c.isdigit() for c in value) and any(c.isalpha() for c in value)
    )


def _is_secret(name: str, value: str, *, quoted: bool, assigned: bool = False) -> bool:
    """Whether `value`, given to `name`, is a secret. `assigned` is for the
    `NAME=value` of a .env file, where nearly anything may be one."""
    if _PLACEHOLDER.match(value) or _PLAIN_KEYS.search(name) or _PATH.match(value):
        return False
    weak = bool(_WEAK_NAME.search(name)) and not _STRONG_KEY.search(name)
    env = name.isupper()
    if quoted:
        # The name of a setting, not its value: {"api_key": "API_KEY"}
        if name.lower().endswith(value.lower()) or re.fullmatch(r"[A-Z]+(?:_[A-Z]+)+", value):
            return False
        if any(c.isspace() for c in value):  # a passphrase, or the label of a form
            return not weak and len(value) <= 100 and (env or _looks_random(value, 8))
        return not weak or _looks_random(value, 8)
    if _CODE.match(value) or _TYPE.match(value):
        return False
    if env and (assigned or not weak):
        return not name.endswith("_KEY") or not weak or _looks_random(value, 6) or len(value) >= 16
    # Prose ('token: required') and code ('password=password') look the same but
    # for the value: a real one has letters and digits.
    return _looks_random(value, 6)


class SecretRedactor(Rewriter):
    """Masks secrets with `[redacted]`. `found` counts what it masked, by kind;
    `values` holds those that are recognisable on their own."""

    def __init__(self) -> None:
        self.found: Counter[str] = Counter()
        self.values: set[str] = set()

    def text(self, value: str) -> str:
        value = _PEM.sub(self._private_key, value)
        for kind, pattern in _TOKENS:
            value = pattern.sub(self._token(kind), value)
        value = _BEARER.sub(self._credential("authorization header"), value)
        value = _URL.sub(self._credential("password in a URL"), value)
        for pattern in (_ENV_LINE, *_QUOTED, *_QUOTED_FLAG, _PAIR, _PLAIN, _FLAG):
            value = pattern.sub(self._assignment, value)
        return value

    def without_found(self, value: Any) -> Any:
        """`value`, a JSON value, with the secrets found so far masked wherever
        they stand, such as in the bare text a dream replaced."""
        if not self.values:
            return value
        longest_first = sorted(self.values, key=lambda v: (-len(v), v))
        pattern = re.compile("|".join(map(re.escape, longest_first)))

        def mask(v: Any) -> Any:
            if isinstance(v, str):
                return pattern.sub(SECRET_MARKER, v)
            if isinstance(v, list):
                return [mask(x) for x in v]
            return {k: mask(x) for k, x in v.items()} if isinstance(v, dict) else v

        return mask(value)

    def _item(self, key: Any, value: Any, keep: frozenset[str]) -> Any:
        if (
            isinstance(key, str)
            and isinstance(value, str)
            and len(value) >= 4
            and _NAME_ONLY.fullmatch(key)
            and _is_secret(key, value, quoted=True)
        ):
            self._note(key, value)
            return SECRET_MARKER
        return super()._item(key, value, keep)

    def _note(self, kind: str, value: str) -> None:
        self.found[kind] += 1
        if _looks_random(value, 8):
            self.values.add(value)

    def _private_key(self, m: re.Match[str]) -> str:
        if not _PEM_LINE.search(m["body"]):  # code that looks for keys
            return m.group()
        self.found["private key"] += 1
        return SECRET_MARKER

    def _token(self, kind: str) -> Callable[[re.Match[str]], str]:
        def replace(m: re.Match[str]) -> str:
            self._note(kind, m.group())
            return SECRET_MARKER

        return replace

    def _credential(self, kind: str) -> Callable[[re.Match[str]], str]:
        def replace(m: re.Match[str]) -> str:
            if _PLACEHOLDER.match(m["value"]):
                return m.group()
            self._note(kind, m["value"])
            return m["keep"] + SECRET_MARKER

        return replace

    def _assignment(self, m: re.Match[str]) -> str:
        groups = m.groupdict()
        name, value = groups["name"], groups["value"]
        bare = m.re in (_ENV_LINE, _PLAIN, _FLAG)
        # The end of a call or a list item, not of the secret.
        core = value.rstrip("),;}]") if bare and not name.isupper() else value
        if bare and (_PLACEHOLDER.match(value) or _CODE.match(value)):
            return m.group()
        if groups.get("comma") and not (name.isupper() or name.startswith("-")):
            return m.group()
        assigned = (groups.get("eq") or "").strip() == "=" and " " not in groups["eq"]
        if len(core) < 4 or not _is_secret(name, core, quoted=not bare, assigned=assigned):
            return m.group()
        self._note(name.lstrip("-"), core)
        return groups["keep"] + SECRET_MARKER + value[len(core) :]
