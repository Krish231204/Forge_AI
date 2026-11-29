"""Loader for the committed prompt files in `prompts/`.

Prompts live as files rather than string literals for three reasons: the spec
requires the generation prompts to be committed as evidence, a reviewer can
read them without reading Python, and every run records which file produced
which artifact so a scorecard can be traced back to the exact prompt text.

Format is a markdown header (ignored), then `---SYSTEM---` and `---USER---`
sections. Placeholders are `{named}` and filled with `.format_map`, so a
missing key raises instead of silently producing a prompt with a literal
`{corpus}` in it -- which a small model will cheerfully answer anyway.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


class _Safe(dict):
    def __missing__(self, key):  # pragma: no cover
        raise KeyError(f"prompt placeholder {{{key}}} was not supplied")


@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

    def render(self, **kwargs) -> tuple[str, str]:
        return self.system, self.user_template.format_map(_Safe(**kwargs))

    @property
    def path(self) -> str:
        return f"prompts/{self.name}.md"


_cache: dict[str, Prompt] = {}


def load(name: str) -> Prompt:
    if name in _cache:
        return _cache[name]

    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt file missing: {path}")
    raw = path.read_text(encoding="utf-8")

    if "---SYSTEM---" not in raw or "---USER---" not in raw:
        raise ValueError(f"{path} must contain ---SYSTEM--- and ---USER--- markers")

    _, rest = raw.split("---SYSTEM---", 1)
    system, user = rest.split("---USER---", 1)
    prompt = Prompt(name=name, system=system.strip(), user_template=user.strip())
    _cache[name] = prompt
    return prompt
