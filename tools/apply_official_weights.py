"""Register the official 10/03 scoring-weight announcement as a new preset in
``arena/config.py`` -- ``python tools/apply_official_weights.py --w-time X
--w-g Y --w-pos Z [--name official_1003] [--set-default] [--dry-run]``.

Does a precise, structural rewrite of ``arena/config.py`` (locates the
``_SCORE_WEIGHT_PRESETS`` dict literal, the ``ScorePreset`` Literal alias, and
the ``score_preset`` dataclass-field default by exact anchor text, not a
blind find/replace), so it is safe to run against the real file:

- Re-running with the same ``--name``/weights is a no-op (idempotent): the
  dict entry is updated in place rather than appended again, and the
  ``ScorePreset`` Literal / default-field edits are skipped once already
  present/equal.
- ``--dry-run`` prints a unified diff and writes nothing.
- ``--set-default`` also points ``ArenaConfig.score_preset``'s default at the
  new preset name; existing presets (incl. ``host_exe_0919``, which
  ``tests/test_host_parity.py`` pins explicitly by name) are left untouched
  either way.

Never touches ``arena/cli.py`` (its ``--score-preset`` argparse ``choices``
stays fixed to the two presets known at CLI-authoring time; call
``ArenaConfig(score_preset=...)`` directly, e.g. from ``tools/regress.py``,
to use a preset added by this tool).
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "arena" / "config.py"

_DICT_RE = re.compile(
    r"(_SCORE_WEIGHT_PRESETS: Dict\[str, Tuple\[float, float, float\]\] = \{\n)(.*?)(\n\}\n)",
    re.DOTALL,
)
_ENTRY_RE = re.compile(r'^[ \t]*"([^"]+)":\s*\(([^)]*)\),[ \t]*$', re.MULTILINE)
_LITERAL_RE = re.compile(r"(ScorePreset = Literal\[)([^\]]*)(\])")
_DEFAULT_RE = re.compile(r'(score_preset: ScorePreset = )"([^"]+)"')


def _fmt(x: float) -> str:
    """Match the file's existing style: always an explicit float literal
    (``10000.0``, not ``10000``)."""
    return repr(float(x))


def build_new_text(text: str, name: str, w_time: float, w_g: float, w_pos: float, set_default: bool) -> str:
    m = _DICT_RE.search(text)
    if not m:
        raise SystemExit("could not locate _SCORE_WEIGHT_PRESETS dict literal in arena/config.py -- refusing to touch the file")

    entries: list[list[str]] = []
    for em in _ENTRY_RE.finditer(m.group(2)):
        entries.append([em.group(1), em.group(2)])
    keys = [e[0] for e in entries]

    new_val = f"{_fmt(w_time)}, {_fmt(w_g)}, {_fmt(w_pos)}"
    if name in keys:
        entries[keys.index(name)][1] = new_val
    else:
        entries.append([name, new_val])

    new_body = "\n".join(f'    "{k}": ({v}),' for k, v in entries)
    text = text[: m.start()] + m.group(1) + new_body + m.group(3) + text[m.end() :]

    lm = _LITERAL_RE.search(text)
    if not lm:
        raise SystemExit("could not locate 'ScorePreset = Literal[...]' in arena/config.py -- refusing to touch the file")
    literal_names = re.findall(r'"([^"]+)"', lm.group(2))
    if name not in literal_names:
        text = text[: lm.start()] + lm.group(1) + lm.group(2) + f', "{name}"' + lm.group(3) + text[lm.end() :]

    if set_default:
        dm = _DEFAULT_RE.search(text)
        if not dm:
            raise SystemExit('could not locate \'score_preset: ScorePreset = "..."\' default field in arena/config.py -- refusing to touch the file')
        if dm.group(2) != name:
            text = text[: dm.start()] + dm.group(1) + f'"{name}"' + text[dm.end() :]

    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--w-time", type=float, required=True, help="W_time (R14/R22)")
    p.add_argument("--w-g", type=float, required=True, help="W_G (R15/R22)")
    p.add_argument("--w-pos", type=float, required=True, help="W_pos (R16/R22)")
    p.add_argument("--name", default="official_1003", help="preset key to write (default: official_1003)")
    p.add_argument("--set-default", action="store_true", help="also make this preset ArenaConfig's default score_preset")
    p.add_argument("--dry-run", action="store_true", help="print a unified diff, write nothing")
    args = p.parse_args(argv)

    old_text = CONFIG_PATH.read_text(encoding="utf-8")
    new_text = build_new_text(old_text, args.name, args.w_time, args.w_g, args.w_pos, args.set_default)

    if old_text == new_text:
        print(f"[apply_official_weights] no change: preset '{args.name}' = "
              f"({_fmt(args.w_time)}, {_fmt(args.w_g)}, {_fmt(args.w_pos)}) already present"
              + (" and already default" if args.set_default else "") + f" in {CONFIG_PATH}")
        return 0

    if args.dry_run:
        diff = difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=str(CONFIG_PATH),
            tofile=str(CONFIG_PATH) + " (dry-run)",
        )
        sys.stdout.writelines(diff)
        print(f"\n[apply_official_weights] dry-run: no file written (target preset '{args.name}')")
        return 0

    CONFIG_PATH.write_text(new_text, encoding="utf-8")
    print(f"[apply_official_weights] wrote preset '{args.name}' = "
          f"({_fmt(args.w_time)}, {_fmt(args.w_g)}, {_fmt(args.w_pos)}) to {CONFIG_PATH}"
          + (" and set it as the default score_preset" if args.set_default else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
