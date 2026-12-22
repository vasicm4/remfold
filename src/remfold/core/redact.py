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
        if isinstance(value, list):
            return [self.json(v, keep) for v in value]
        if isinstance(value, dict):
            return {
                k if k in keep else self.text(k): v if k in keep else self.json(v, keep)
                for k, v in value.items()
            }
        return value

    def found_in(self, value: Any) -> bool:
        return self.json(value) != value


# ---------------------------------------------------------------- patterns

# Where a token may start: not inside a word. Tool calls are logged as JSON, so
# the 'n' of an escaped newline before it is not part of the word.
_START = r"(?:(?<![A-Za-z0-9_\\-])|(?<=\\[nrt]))"

# Between the lines of a key: line breaks, also escaped ones, and the line
# numbers that file viewers add.
_SEP = r"(?:\s|\\+[nrt]|\d{1,6}[\t:|\u2192])"
_PEM = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
    rf"(?:{_SEP}*+[A-Z][A-Za-z-]{{2,20}}: [^\n\\]{{0,200}})*+"  # 'Proc-Type: 4,ENCRYPTED'
    # The END line is missing when the output was cut.
    rf"(?:{_SEP}++[A-Za-z0-9+/=]{{16,}}+)*+"
    rf"(?:{_SEP}*+(?:[A-Za-z0-9+/=]{{1,80}}+{_SEP}++)?-----END [A-Z0-9 ]{{0,50}}-----)?+"
)

# Whole tokens that are secrets wherever they appear.
_TOKENS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", _PEM),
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

# Names whose value is a secret. The name has to end there: 'max_tokens' and
# 'tokenizer' do not count. An upper-case name may be any '..._KEY'.
_NAME = (
    r"(?:[A-Za-z0-9_-]{0,60}?(?i:password|passwd|passphrase|secret|token"
    r"|(?:api|access|secret|private|account|encryption|signing|master)[_-]?key)"
    r"|[A-Z0-9_]{1,60}_KEY)"
)
# '..._KEY' names that hold no secret.
_PLAIN_KEYS = re.compile(r"(?:PUBLIC|PUBLISHABLE|PRIMARY|FOREIGN|SORT|PARTITION|CACHE)_KEY$")
_QUOTE = r"\\{0,3}[\"'`]"

_BEARER = re.compile(
    rf"(?P<keep>{_START}(?i:bearer|authorization:\s{{0,3}}(?:basic|token))\s{{1,3}})"
    r"(?=[A-Za-z._~+/=-]*\d)(?P<value>[\w.~+/=-]{16,})"
)
_URL = re.compile(r"(?P<keep>://[^\s:/@\"'\\]{0,100}:)(?P<value>[^\s/@\"'\\]{1,200})(?=@)")
# "password": "x", also with the quotes escaped, and PASSWORD="x".
_QUOTED = re.compile(
    rf"(?P<keep>{_START}(?P<name>{_NAME})(?:{_QUOTE})?\s{{0,3}}(?:=>|:=|[:=])\s{{0,3}}"
    rf"(?P<q>{_QUOTE}))(?P<value>(?:(?!(?P=q))\S){{4,2000}})(?=(?P=q))"
)
# API_KEY=x, password: x, --token=x and ?access_token=x, without quotes.
_PLAIN = re.compile(
    rf"(?P<keep>{_START}(?P<name>{_NAME})(?P<eq>[ \t]{{0,3}}[:=][ \t]{{0,3}}))"
    r"(?P<value>[^\s\"'`\\]{4,2000})"
)
_FLAG = re.compile(
    rf"(?P<keep>(?<![\w-])(?P<name>--?{_NAME})[ \t]{{1,3}})(?P<value>[^\s\"'`\\]{{4,2000}})"
)

# Values that stand for a secret rather than being one: $VAR, <your key>, %s,
# {{ template }}, ****, and what is masked already.
_PLACEHOLDER = re.compile(r"[$<{%*(\[]|(?i:true|false|none|null|undefined|x{4,}|\.{3})$")
# Code that fetches it: get_token(), os.environ["X"], process.env.X
_CODE = re.compile(
    r"[A-Za-z_]\w*(?:\.\w+)*[\[(]"
    r"|(?:process|import|os|self|this|settings|config|env|secrets|vars|var|local|args)\."
)


def _is_secret(m: re.Match[str]) -> bool:
    name, value = m.group("name"), m.group("value")
    if _PLACEHOLDER.match(value) or _PLAIN_KEYS.search(name):
        return False
    if m.re is _QUOTED:
        return True
    if _CODE.match(value):
        return False
    if m.re is _PLAIN and name.isupper() and m.group("eq") == "=":
        return True  # a line of a .env file
    # Prose ('token: required') and code ('password: string', 'token=token')
    # look the same but for the value: a real one has letters and digits.
    return len(value) >= 6 and any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


class SecretRedactor(Rewriter):
    """Masks secrets with `[redacted]`. `found` counts what it masked, by kind."""

    def __init__(self) -> None:
        self.found: Counter[str] = Counter()

    def text(self, value: str) -> str:
        for kind, pattern in _TOKENS:
            value = pattern.sub(self._mask(kind), value)
        value = _BEARER.sub(self._mask("authorization header"), value)
        value = _URL.sub(self._mask("password in a URL"), value)
        for pattern in (_QUOTED, _PLAIN, _FLAG):
            value = pattern.sub(self._mask(None), value)
        return value

    def _mask(self, kind: str | None) -> Callable[[re.Match[str]], str]:
        """The replacement for a match. Without a `kind` it is an assignment,
        named after what is assigned to."""

        def replace(m: re.Match[str]) -> str:
            groups = m.groupdict()
            if not groups:
                self.found[kind or ""] += 1
                return SECRET_MARKER
            if kind is None and not _is_secret(m) or _PLACEHOLDER.match(groups["value"]):
                return m.group()
            tail = ""
            if m.re is _PLAIN and not groups["name"].isupper():
                # The next parameter of a URL, or the rest of a call.
                cut = re.search(r"[&,;)}\]]", groups["value"])
                tail = groups["value"][cut.start() :] if cut else ""
            self.found[kind or groups["name"].lstrip("-")] += 1
            return groups["keep"] + SECRET_MARKER + tail

        return replace
