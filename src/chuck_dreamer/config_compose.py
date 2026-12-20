"""Compose the config tree: base files, group variants, profiles, overrides.

The layers, lowest to highest (last wins):

1. ``configs/base/*.yaml`` -- every repository default, one file per topic.
   Together they fix the set of keys: after the base, the tree is locked,
   and a later layer that names a key the base does not have is an error
   (except under :data:`OPEN_PATHS`, the free-form component params and
   component maps).
2. **Group variants.** A group is a directory ``<group>/`` with a
   ``_group.yaml`` (``package``: where its variants mount, ``default``,
   ``order``) and one file per variant. One variant per group is chosen; its
   body is mounted at the package and merged. Groups merge in ``(order,
   name)`` order, and two groups writing the same key is an error unless the
   later file lists the key under ``override:``.
3. **Profile** (``-p name``: ``profiles/<name>.yaml``) and 4. **``-c``
   files**: whole-tree overlays. Their ``defaults:`` list picks group
   variants (``- safety: lab_box``) and names parent profiles (``- bench``).
5. **CLI shortcuts** (``--policy``, ``--duration``, ...) and 6. **``-o``
   overrides**, one layer each.

Group choices are settled before anything merges: each group's default,
then the profile, then the ``-c`` files, then ``-g group=variant`` (last
wins). Only the chosen variant is merged, so switching a variant on the
command line never leaves the profile's variant behind.

Files may carry these top-level meta keys, which are removed before merging:
``defaults`` (parents / group choices), ``requires`` (variants only: group
choices this variant needs), ``override`` (variants only: keys it may take
over from an earlier group) and ``package`` (variants only: mount point
override; ``_global_`` mounts at the root).

Component nodes -- ``runtime.backend``, ``runtime.policy``,
``runtime.leader`` and every entry of the ``runtime.sensors`` /
``runtime.perception`` maps -- are ``{target, params}`` specs. A layer that
changes a component's ``target`` replaces its ``params`` (map entries: the
whole entry) instead of merging into the old ones. The two maps are
authored as ``name: {target, params, order}`` and handed to the runtime as
lists sorted by ``order``; an entry set to ``null`` is dropped, and a list
in a layer replaces the whole map (the pre-map form keeps working).

Every merge records which layer set which key (:attr:`Composed.provenance`),
and the result carries a :class:`Composition` record from which the same
config can be composed again.
"""

from __future__ import annotations

import functools
import logging
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, cast

from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import ConfigKeyError, ConfigTypeError, OmegaConfBaseException

logger = logging.getLogger(__name__)

__all__ = [
  "BASE_DIR", "COMPONENT_MAPS", "Composed", "Composition", "ConfigError", "GroupInfo",
  "OPEN_PATHS", "REPO_CONFIG_DIR", "RENAMED_KEYS", "compose", "component_list",
  "discover_groups", "search_dirs",
]

REPO_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "configs"
BASE_DIR        = REPO_CONFIG_DIR / "base"
ENV_PATH        = "CHUCK_CONFIG_PATH"
GLOBAL_PACKAGE  = "_global_"
GROUP_META_FILE = "_group.yaml"
PROFILES_DIR    = "profiles"
META_KEYS       = ("defaults", "requires", "override", "package")
# Directories under a config dir that are not groups.
_NOT_GROUPS     = {"base", PROFILES_DIR}

# Subtrees whose keys the base does not fix: component params are keyword
# arguments of whatever the target is, and the component maps are named by
# the user. `composition` is written by the loader.
OPEN_PATHS: tuple[str, ...] = (
  "runtime.backend.params",
  "runtime.policy.params",
  "runtime.leader.params",
  "runtime.sensors",
  "runtime.perception",
  "training.data.tag_weights",   # tag -> sampling weight
  "composition",
)
# Named maps of {target, params, order}, handed to the runtime as lists.
COMPONENT_MAPS: tuple[str, ...] = ("runtime.sensors", "runtime.perception")
# Single {target, params} components.
COMPONENTS: tuple[str, ...] = ("runtime.backend", "runtime.policy", "runtime.leader")

# Keys that moved: old dotted path -> new dotted path. A layer that still
# uses the old path is rewritten, with a warning naming the file.
RENAMED_KEYS: dict[str, str] = {
  "runtime.logging.rerun.rrd_dir": "runtime.logging.dir",
}


class ConfigError(ValueError):
  """A config that cannot be composed: bad file, unknown key or choice, clash."""


# -- records -------------------------------------------------------------------


@dataclass(frozen=True)
class GroupInfo:
  """One config group: where it mounts and which variants exist."""

  name:     str
  package:  str               # dotted mount point, or "_global_"
  default:  str | None
  order:    int
  variants: Mapping[str, Path]  # name -> file (first config dir that has it)

  def variant(self, name: str) -> Path:
    if name not in self.variants:
      raise ConfigError(
        f"no variant {name!r} in config group {self.name!r}; "
        f"available: {sorted(self.variants) or 'none'}")
    return self.variants[name]


@dataclass
class Composition:
  """How a config was put together -- enough to compose it again.

  ``groups`` holds the *final* choice of every group, so a rebuild does not
  depend on the profile still choosing the same variants.
  """

  profile:     str | None = None
  configs:     list[str] = field(default_factory=list)
  groups:      dict[str, str | None] = field(default_factory=dict)
  aliases:     dict[str, Any] = field(default_factory=dict)
  overrides:   list[str] = field(default_factory=list)
  config_dirs: list[str] = field(default_factory=list)
  git_commit:  str | None = None
  git_dirty:   bool | None = None

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, raw: Mapping[str, Any]) -> "Composition":
    known = {f for f in cls.__dataclass_fields__}
    return cls(**{k: v for k, v in dict(raw).items() if k in known})

  def command_line(self) -> list[str]:
    """The global CLI arguments that compose this config again."""
    args: list[str] = []
    for d in self.config_dirs:
      args += ["--config-dir", d]
    if self.profile:
      args += ["-p", self.profile]
    for c in self.configs:
      args += ["-c", c]
    for g, v in self.groups.items():
      args += ["-g", f"{g}={'null' if v is None else v}"]
    return args


@dataclass
class Composed:
  """A composed config plus where every value in it came from."""

  cfg:            DictConfig
  provenance:     dict[str, list[str]]       # dotted leaf path -> sources, in merge order
  choices:        dict[str, str | None]      # group -> chosen variant
  choice_sources: dict[str, str]             # group -> what made the choice
  layers:         list[str]                  # every layer, in merge order
  composition:    Composition

  def explain(self, key: str = "") -> list[tuple[str, list[str]]]:
    """``(path, sources)`` for ``key``, the keys under it, and any ancestor that set it whole."""
    out = []
    for path, sources in self.provenance.items():
      if not key or path == key or path.startswith(key + ".") or key.startswith(path + "."):
        out.append((path, sources))
    return sorted(out)


@dataclass
class _Layer:
  source:   str
  data:     dict[str, Any]          # whole-tree, plain containers
  kind:     str                     # base | group | profile | config | cli
  group:    str | None = None
  override: tuple[str, ...] = ()


# -- search path and discovery ------------------------------------------------


def search_dirs(config_dirs: Iterable[str | os.PathLike] = ()) -> list[Path]:
  """Config dirs, searched first to last: ``--config-dir``, ``$CHUCK_CONFIG_PATH``, ``configs/``.

  User directories are never searched implicitly (no ``~/.config``
  default): a config should not change because of where it runs.
  """
  dirs: list[Path] = [Path(d).expanduser() for d in config_dirs]
  env = os.environ.get(ENV_PATH, "")
  dirs += [Path(p).expanduser() for p in env.split(os.pathsep) if p]
  dirs.append(REPO_CONFIG_DIR)
  seen: set[Path] = set()
  out:  list[Path] = []
  for d in dirs:
    r = d.resolve()
    if r in seen:
      continue
    if not r.is_dir():
      raise ConfigError(f"config dir {str(d)!r} does not exist")
    seen.add(r)
    out.append(r)
  return out


def discover_groups(dirs: Sequence[Path]) -> dict[str, GroupInfo]:
  """Every group on the search path; metadata and variants from the first dir that has them."""
  meta:     dict[str, tuple[Path, dict[str, Any]]] = {}
  variants: dict[str, dict[str, Path]] = {}
  for d in dirs:
    for sub in sorted(p for p in d.iterdir() if p.is_dir() and p.name not in _NOT_GROUPS):
      meta_file = sub / GROUP_META_FILE
      if meta_file.is_file() and sub.name not in meta:
        meta[sub.name] = (meta_file, _read_yaml(meta_file))
      found = variants.setdefault(sub.name, {})
      for f in sorted(sub.glob("*.yaml")):
        if f.name != GROUP_META_FILE:
          found.setdefault(f.stem, f)
  groups: dict[str, GroupInfo] = {}
  for name, (meta_file, raw) in meta.items():
    unknown = set(raw) - {"package", "default", "order", "description"}
    if unknown:
      raise ConfigError(f"{meta_file}: unknown keys {sorted(unknown)}")
    if not raw.get("package"):
      raise ConfigError(f"{meta_file}: `package` (the mount point) is required")
    groups[name] = GroupInfo(
      name=name, package=str(raw["package"]),
      default=None if raw.get("default") is None else str(raw["default"]),
      order=int(raw.get("order", 50)), variants=variants.get(name, {}),
    )
    if groups[name].default is not None:
      groups[name].variant(cast(str, groups[name].default))
  return groups


def find_profile(name: str, dirs: Sequence[Path]) -> Path:
  """A profile by name (``profiles/<name>.yaml`` on the search path) or by file path."""
  as_path = Path(name).expanduser()
  if as_path.suffix in (".yaml", ".yml") or os.sep in name:
    if not as_path.is_file():
      raise ConfigError(f"profile file {name!r} does not exist")
    return as_path.resolve()
  for d in dirs:
    p = d / PROFILES_DIR / f"{name}.yaml"
    if p.is_file():
      return p
  available = sorted({p.stem for d in dirs for p in (d / PROFILES_DIR).glob("*.yaml")})
  raise ConfigError(f"no profile {name!r}; available: {available or 'none'}")


# -- file reading -------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
  try:
    loaded = OmegaConf.load(path)
  except OmegaConfBaseException as e:
    raise ConfigError(f"{path}: {e}") from e
  except Exception as e:                                   # noqa: BLE001 -- yaml syntax errors
    raise ConfigError(f"{path}: cannot parse: {e}") from e
  raw = OmegaConf.to_container(loaded, resolve=False)
  if raw is None:
    return {}
  if not isinstance(raw, dict):
    raise ConfigError(f"{path}: a config file must be a mapping, got {type(raw).__name__}")
  return cast("dict[str, Any]", raw)


def _split_meta(path: Path, raw: dict[str, Any], *, allowed: Iterable[str]) -> tuple[dict[str, Any], dict[str, Any]]:
  meta = {k: raw[k] for k in META_KEYS if k in raw}
  bad  = set(meta) - set(allowed)
  if bad:
    raise ConfigError(f"{path}: {sorted(bad)} may only appear in a group variant file")
  body = {k: v for k, v in raw.items() if k not in META_KEYS}
  return meta, body


def _str_list(path: Path, key: str, value: Any) -> list[str]:
  if value is None:
    return []
  if isinstance(value, str):
    return [value]
  if isinstance(value, list) and all(isinstance(v, str) for v in value):
    return list(value)
  raise ConfigError(f"{path}: `{key}` must be a string or a list of strings")


# -- profiles and -c files ----------------------------------------------------


@dataclass
class _ProfileFile:
  path:    Path
  label:   str
  body:    dict[str, Any]
  choices: list[tuple[str, str | None]]


def _profile_chain(path: Path, label: str, dirs: Sequence[Path], stack: tuple[Path, ...] = ()) -> list[_ProfileFile]:
  """``path`` and its parent profiles, parents first (each file once)."""
  if path in stack:
    cycle = " -> ".join(str(p) for p in (*stack, path))
    raise ConfigError(f"profile inheritance cycle: {cycle}")
  meta, body = _split_meta(path, _read_yaml(path), allowed=("defaults",))
  chain:   list[_ProfileFile] = []
  choices: list[tuple[str, str | None]] = []
  entries = meta.get("defaults") or []
  if not isinstance(entries, list):
    raise ConfigError(f"{path}: `defaults` must be a list")
  for entry in entries:
    if isinstance(entry, str):
      parent = find_profile(entry, dirs)
      for item in _profile_chain(parent, f"profile {entry}", dirs, (*stack, path)):
        if all(item.path != c.path for c in chain):
          chain.append(item)
    elif isinstance(entry, dict) and len(entry) == 1:
      (group, variant), = entry.items()
      choices.append((str(group), None if variant is None else str(variant)))
    else:
      raise ConfigError(
        f"{path}: each `defaults` entry is a parent profile name or "
        f"one `group: variant` pair; got {entry!r}")
  chain.append(_ProfileFile(path=path, label=label, body=body, choices=choices))
  return chain


# -- group variants -----------------------------------------------------------


@dataclass
class _VariantFile:
  group:    str
  name:     str
  path:     Path
  body:     dict[str, Any]
  package:  str
  requires: dict[str, list[str]]
  override: tuple[str, ...]


def _variant_chain(info: GroupInfo, name: str, stack: tuple[str, ...] = ()) -> list[_VariantFile]:
  """Variant ``name`` and the variants it extends, parents first (each once)."""
  if name in stack:
    raise ConfigError(f"variant inheritance cycle in group {info.name!r}: {' -> '.join((*stack, name))}")
  path       = info.variant(name)
  meta, body = _split_meta(path, _read_yaml(path), allowed=META_KEYS)
  chain: list[_VariantFile] = []
  for parent in _str_list(path, "defaults", meta.get("defaults")):
    for item in _variant_chain(info, parent, (*stack, name)):
      if all(item.path != c.path for c in chain):
        chain.append(item)
  requires_raw = meta.get("requires") or {}
  if not isinstance(requires_raw, dict):
    raise ConfigError(f"{path}: `requires` must map group -> variant(s)")
  requires = {str(g): _str_list(path, f"requires.{g}", v) for g, v in requires_raw.items()}
  chain.append(_VariantFile(
    group=info.name, name=name, path=path, body=body,
    package=str(meta.get("package") or info.package), requires=requires,
    override=tuple(_str_list(path, "override", meta.get("override"))),
  ))
  return chain


def _display(path: Path) -> str:
  """``path`` relative to the repository when it is inside it."""
  try:
    return str(path.resolve().relative_to(REPO_CONFIG_DIR.parent))
  except ValueError:
    return str(path)


def _mount(package: str, body: dict[str, Any]) -> dict[str, Any]:
  if package == GLOBAL_PACKAGE:
    return body
  out: dict[str, Any] = body
  for part in reversed(package.split(".")):
    out = {part: out}
  return out


def _parse_group_spec(spec: str) -> tuple[str, str | None]:
  group, sep, variant = spec.partition("=")
  if not sep or not group:
    raise ConfigError(f"-g expects group=variant, got {spec!r}")
  variant = variant.strip()
  return group.strip(), None if variant.lower() in ("", "null", "none") else variant


# -- tree helpers -------------------------------------------------------------


def _leaves(data: Any, prefix: str = "") -> list[str]:
  """Dotted paths of every value a layer sets (a dict is descended, anything else is a leaf)."""
  if isinstance(data, dict) and data:
    out: list[str] = []
    for k, v in data.items():
      out += _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    return out
  return [prefix] if prefix else []


def _get(data: Mapping[str, Any], path: str, default: Any = None) -> Any:
  node: Any = data
  for part in path.split("."):
    if not isinstance(node, Mapping) or part not in node:
      return default
    node = node[part]
  return node


_MISSING = object()


def _pop(data: dict[str, Any], path: str) -> Any:
  parts = path.split(".")
  node: Any = data
  for part in parts[:-1]:
    if not isinstance(node, dict) or part not in node:
      return _MISSING
    node = node[part]
  if not isinstance(node, dict) or parts[-1] not in node:
    return _MISSING
  return node.pop(parts[-1])


def _put(data: dict[str, Any], path: str, value: Any) -> None:
  parts = path.split(".")
  node  = data
  for part in parts[:-1]:
    node = node.setdefault(part, {})
  node[parts[-1]] = value


def _overlaps(a: str, b: str) -> bool:
  return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def _cfg_select(cfg: DictConfig, path: str) -> Any:
  """The raw (unresolved) value at ``path``, or ``_MISSING``."""
  node: Any = cfg
  for part in path.split("."):
    if not isinstance(node, DictConfig) or part not in node:
      return _MISSING
    node = node._get_node(part)                            # noqa: SLF001 -- raw, no resolution
    if node is None:
      return _MISSING
  if isinstance(node, (DictConfig, ListConfig)):
    return node
  return node._value()                                     # noqa: SLF001


def _open(cfg: DictConfig) -> None:
  """Unlock :data:`OPEN_PATHS` (a replaced node loses the flag, so this runs after every merge)."""
  for path in OPEN_PATHS:
    node = _cfg_select(cfg, path)
    if isinstance(node, DictConfig):
      OmegaConf.set_struct(node, False)


# -- per-layer preparation ----------------------------------------------------


def _apply_renames(data: dict[str, Any], source: str) -> None:
  for old, new in RENAMED_KEYS.items():
    value = _pop(data, old)
    if value is _MISSING:
      continue
    logger.warning("%s: `%s` is now `%s`; please update the file", source, old, new)
    if _get(data, new, _MISSING) is _MISSING:
      _put(data, new, value)


def _prepare_components(cfg: DictConfig, layer: _Layer, provenance: dict[str, list[str]]) -> None:
  """Apply the component rules to ``cfg`` before ``layer`` merges into it.

  * a list for a component map replaces the map: the layer's list becomes
    a map, and the current map is emptied;
  * a map entry whose ``target`` changes is replaced whole;
  * a component whose ``target`` changes loses its old ``params``.
  """
  data = layer.data
  for path in COMPONENT_MAPS:
    value = _get(data, path, _MISSING)
    if value is _MISSING:
      continue
    if value is None or isinstance(value, list):
      entries = value or []
      _put(data, path, {f"item{i}": e for i, e in enumerate(entries)})
      OmegaConf.update(cfg, path, {}, merge=False)
      provenance.setdefault(path, []).append(f"{layer.source} (replaced the whole map)")
      continue
    if not isinstance(value, dict):
      raise ConfigError(f"{layer.source}: `{path}` must be a map of name -> {{target, params}}")
    current = _cfg_select(cfg, path)
    for name, entry in value.items():
      if not isinstance(entry, dict) or "target" not in entry or not isinstance(current, DictConfig):
        continue
      old = _cfg_select(cfg, f"{path}.{name}.target")
      if old is not _MISSING and old != entry["target"]:
        OmegaConf.update(cfg, f"{path}.{name}", None, merge=False)
  for path in COMPONENTS:
    target = _get(data, f"{path}.target", _MISSING)
    if target is _MISSING:
      continue
    old = _cfg_select(cfg, f"{path}.target")
    if old is not _MISSING and old != target and _cfg_select(cfg, f"{path}.params") is not _MISSING:
      OmegaConf.update(cfg, f"{path}.params", {}, merge=False)
      provenance.setdefault(f"{path}.params", []).append(
        f"{layer.source} (target changed: old params dropped)")


def _check_cli_choice(cfg: DictConfig, layer: _Layer, cli_groups: Mapping[str, tuple[GroupInfo, str | None]]) -> None:
  """A profile / -c file must not swap the component a command-line ``-g`` chose."""
  for name, (info, variant) in cli_groups.items():
    if info.package == GLOBAL_PACKAGE:
      continue
    target  = _get(layer.data, f"{info.package}.target", _MISSING)
    current = _cfg_select(cfg, f"{info.package}.target")
    if target is not _MISSING and current is not _MISSING and target != current:
      raise ConfigError(
        f"{layer.source} sets {info.package}.target={target!r}, but the command line chose "
        f"{name}={variant}. Choose the {name} in the file's `defaults:` instead "
        f"(- {name}: <variant>), or drop it from the command line")


# -- git ------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _git_state() -> tuple[str | None, bool | None]:
  try:
    head = subprocess.run(
      ["git", "-C", str(REPO_CONFIG_DIR), "rev-parse", "HEAD"],
      capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    dirty = subprocess.run(
      ["git", "-C", str(REPO_CONFIG_DIR), "status", "--porcelain", "--untracked-files=no"],
      capture_output=True, text=True, timeout=5, check=True).stdout.strip() != ""
    return head or None, dirty
  except (OSError, subprocess.SubprocessError):
    return None, None


# -- component maps -> lists ----------------------------------------------------


def component_list(node: Any, path: str = "component map") -> list[dict[str, Any]]:
  """A component map (or list) as the ordered ``[{target, params}]`` the runtime builds from.

  Entries set to ``None`` are dropped; the rest are sorted by ``order``
  (default 0), ties in the order they were written. Interpolations are kept
  unresolved, so they still resolve against the whole config later.
  """
  raw = OmegaConf.to_container(node, resolve=False) if OmegaConf.is_config(node) else node
  if raw is None:
    return []
  if isinstance(raw, list):
    return [dict(e) for e in raw if e is not None]
  if not isinstance(raw, dict):
    raise ConfigError(f"{path} must be a map of name -> {{target, params}}")
  entries = []
  for idx, (name, entry) in enumerate(raw.items()):
    if entry is None:
      continue
    if not isinstance(entry, dict) or not entry.get("target"):
      raise ConfigError(f"{path}.{name} needs a `target` import path; got {entry!r}")
    order = entry.get("order", 0)
    if isinstance(order, bool) or not isinstance(order, (int, float)):
      raise ConfigError(f"{path}.{name}.order must be a number; got {order!r}")
    spec = {k: v for k, v in entry.items() if k != "order"}
    entries.append((order, idx, spec))
  return [spec for _, _, spec in sorted(entries, key=lambda t: (t[0], t[1]))]


# -- validation of safety-critical subtrees ------------------------------------
#
# Each rule is (key, check, what it must be). A check takes the resolved value
# and returns whether it is acceptable; the helpers below combine into the
# usual shapes. Rules for a subtree run only when that subtree exists.


@dataclass(frozen=True)
class _Check:
  ok:   Callable[[Any], bool]
  what: str


def _is_number(v: Any) -> bool:
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(*, gt: float | None = None, ge: float | None = None) -> _Check:
  bound = f" > {gt}" if gt is not None else f" >= {ge}" if ge is not None else ""
  what  = "a positive number" if gt == 0 else f"a number{bound}"
  return _Check(lambda v: _is_number(v) and (gt is None or v > gt) and (ge is None or v >= ge), what)


def _optional(c: _Check) -> _Check:
  return _Check(lambda v: v is None or c.ok(v), f"null or {c.what}")


def _one_or_list(c: _Check) -> _Check:
  return _Check(lambda v: (len(v) > 0 and all(c.ok(x) for x in v)) if isinstance(v, list) else c.ok(v),
                f"{c.what} or a list of them")


def _list_of(c: _Check, n: int | None = None, what: str = "") -> _Check:
  return _Check(lambda v: isinstance(v, list) and len(v) > 0 and (n is None or len(v) == n)
                and all(c.ok(x) for x in v), what or f"a list of {c.what}s")


def _one_of(*options: str) -> _Check:
  return _Check(lambda v: v in options, f"one of {' '.join(options)}")


_BOOL   = _Check(lambda v: isinstance(v, bool), "true or false")
_STRING = _Check(lambda v: isinstance(v, str), "a string")
_ANY_NUMBER = _num()

_RULES: dict[str, list[tuple[str, _Check]]] = {
  "runtime.control_loop.safety": [
    ("max_velocity",           _one_or_list(_num(gt=0))),
    ("max_acceleration",       _one_or_list(_num(gt=0))),
    ("coast_to_stop_time",     _num(ge=0)),
    ("workspace",              _optional(_list_of(_list_of(_ANY_NUMBER, 3), 2,
                                                  "two corners [[x, y, z], [x, y, z]] in metres"))),
    ("workspace_margin_m",     _num(gt=0)),
    ("workspace_funnel_m",     _optional(_num(gt=0))),
    ("workspace_funnel_face",  _optional(_one_of("x-", "x+", "y-", "y+", "z-", "z+"))),
    ("workspace_inset_m",      _num(ge=0)),
    ("workspace_breach_tol_m", _num(ge=0)),
    ("allow_no_workspace",     _BOOL),
  ],
  "runtime.rig": [
    ("home_qpos",      _optional(_list_of(_ANY_NUMBER, what="a list of joint angles (radians)"))),
    ("follower_port",  _optional(_STRING)),
    ("leader_port",    _optional(_STRING)),
    ("calibration_id", _optional(_STRING)),
  ],
}


def _validate(cfg: DictConfig) -> None:
  """Check the subtrees a wrong value would make unsafe; see ``_RULES``."""
  from omegaconf.errors import InterpolationResolutionError

  def get(path: str) -> Any:
    try:
      value = OmegaConf.select(cfg, path)
    except InterpolationResolutionError as e:
      raise ConfigError(f"{path}: {e}") from e
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value

  problems: list[str] = []
  bad: set[str] = set()
  for root, rules in _RULES.items():
    if OmegaConf.select(cfg, root) is None:
      continue
    for key, check in rules:
      path, v = f"{root}.{key}", get(f"{root}.{key}")
      if not check.ok(v):
        problems.append(f"{path} must be {check.what}; got {v!r}")
        bad.add(path)

  # Checks across values, only once each value is well formed.
  ws_path = "runtime.control_loop.safety.workspace"
  ws = get(ws_path) if ws_path not in bad else None
  if ws is not None and any(a == b for a, b in zip(ws[0], ws[1])):
    problems.append(f"{ws_path} is flat on some axis: {ws!r}")
  home_path = "runtime.rig.home_qpos"
  home  = get(home_path) if home_path not in bad else None
  lower = get("runtime.control_loop.joint_limits.lower")
  if home is not None and isinstance(lower, list) and len(home) != len(lower):
    problems.append(f"{home_path} has {len(home)} joints; joint_limits has {len(lower)}")

  if problems:
    raise ConfigError("invalid config:\n  " + "\n  ".join(problems))


# -- composition ----------------------------------------------------------------


def compose(
  *,
  profile:     str | None = None,
  configs:     Sequence[str] = (),
  groups:      Sequence[str] = (),
  aliases:     Mapping[str, Any] | None = None,
  overrides:   Sequence[str] = (),
  config_dirs: Sequence[str | os.PathLike] = (),
) -> Composed:
  """Compose the config. See the module docstring for the rules."""
  dirs       = search_dirs(config_dirs)
  all_groups = discover_groups(dirs)

  # -- 1. who chooses what -----------------------------------------------------
  profile_chain: list[_ProfileFile] = []
  if profile:
    profile_chain = _profile_chain(find_profile(profile, dirs), f"profile {profile}", dirs)
  config_chains: list[list[_ProfileFile]] = []
  for c in configs:
    path = Path(c).expanduser()
    if not path.is_file():
      raise ConfigError(f"config file {c!r} does not exist")
    config_chains.append(_profile_chain(path.resolve(), f"-c {c}", dirs))

  choices        = {name: g.default for name, g in all_groups.items()}
  choice_sources = {name: "group default" for name in all_groups}

  def choose(group: str, variant: str | None, source: str) -> None:
    if group not in all_groups:
      raise ConfigError(f"{source}: no config group {group!r}; available: {sorted(all_groups)}")
    if variant is not None:
      all_groups[group].variant(variant)
    choices[group]        = variant
    choice_sources[group] = source

  for item in [*profile_chain, *(i for chain in config_chains for i in chain)]:
    for group, variant in item.choices:
      choose(group, variant, item.label)
  cli_groups: dict[str, tuple[GroupInfo, str | None]] = {}
  for spec in groups:
    group, variant = _parse_group_spec(spec)
    choose(group, variant, f"-g {spec}")
    cli_groups[group] = (all_groups[group], variant)

  # -- 2. the layers ---------------------------------------------------------
  base_files = sorted(BASE_DIR.glob("*.yaml"), key=lambda p: (p.stem != "root", p.name))
  if not base_files:
    raise ConfigError(f"no base config in {BASE_DIR}")
  layers: list[_Layer] = []
  for f in base_files:
    meta, body = _split_meta(f, _read_yaml(f), allowed=())
    layers.append(_Layer(source=f"base/{f.name}", data=body, kind="base"))

  variant_files: list[_VariantFile] = []
  for info in sorted(all_groups.values(), key=lambda g: (g.order, g.name)):
    choice = choices[info.name]
    if choice is not None:
      variant_files += _variant_chain(info, choice)
  for vf in variant_files:
    for need, allowed in vf.requires.items():
      if need not in all_groups:
        raise ConfigError(f"{vf.path}: requires unknown group {need!r}")
      if choices[need] not in allowed:
        raise ConfigError(
          f"{vf.group}={vf.name} requires {need} in {allowed}, but {need}={choices[need]} "
          f"(chosen by {choice_sources[need]})")
    layers.append(_Layer(
      source=f"{vf.group}={vf.name} ({_display(vf.path)})", data=_mount(vf.package, vf.body),
      kind="group", group=vf.group, override=vf.override))

  for item in profile_chain:
    layers.append(_Layer(source=f"{item.label} ({_display(item.path)})", data=item.body, kind="profile"))
  for chain in config_chains:
    for item in chain:
      label = item.label if item is chain[-1] else f"{item.label} ({_display(item.path)})"
      layers.append(_Layer(source=label, data=item.body, kind="config"))
  for key, value in (aliases or {}).items():
    if value is not None:
      layers.append(_Layer(source=f"CLI {key}={value}", kind="cli",
                           data=cast("dict[str, Any]", OmegaConf.to_container(
                             OmegaConf.from_dotlist([f"{key}={value}"]), resolve=False))))
  for ov in overrides:
    try:
      parsed = OmegaConf.from_dotlist([ov])
    except OmegaConfBaseException as e:
      raise ConfigError(f"-o {ov}: {e}") from e
    layers.append(_Layer(source=f"-o {ov}", kind="cli",
                         data=cast("dict[str, Any]", OmegaConf.to_container(parsed, resolve=False))))

  # -- 3. merge ----------------------------------------------------------------
  provenance: dict[str, list[str]] = {}
  cfg = OmegaConf.create({})
  base_claims: dict[str, str] = {}
  group_claims: dict[str, tuple[str, str]] = {}   # leaf -> (group, source)
  for layer in layers:
    leaves = _leaves(layer.data)
    if layer.kind == "base":
      for leaf in leaves:
        clash = next((s for p, s in base_claims.items() if _overlaps(p, leaf)), None)
        if clash:
          raise ConfigError(f"{layer.source} and {clash} both set {leaf}")
      base_claims.update({leaf: layer.source for leaf in leaves})
      cfg.merge_with(layer.data)
      for leaf in leaves:
        provenance.setdefault(leaf, []).append(layer.source)
      continue
    if not OmegaConf.is_struct(cfg):
      OmegaConf.set_struct(cfg, True)
      _open(cfg)

    _apply_renames(layer.data, layer.source)
    leaves = _leaves(layer.data)
    if layer.kind == "group":
      for leaf in leaves:
        for claimed, (g, src) in group_claims.items():
          if g != layer.group and _overlaps(claimed, leaf) and not any(
              _overlaps(o, leaf) for o in layer.override):
            raise ConfigError(
              f"{layer.source} and {src} both set {leaf}. Choose one, or list the key "
              f"under `override:` in {layer.source.split(' ')[0]} to let it win")
      group_claims.update({leaf: (cast(str, layer.group), layer.source) for leaf in leaves})
    elif layer.kind in ("profile", "config"):
      _check_cli_choice(cfg, layer, cli_groups)

    _prepare_components(cfg, layer, provenance)
    _open(cfg)
    try:
      cfg.merge_with(layer.data)
    except ConfigKeyError as e:
      key = getattr(e, "full_key", None) or str(e).splitlines()[0]
      raise ConfigError(
        f"{layer.source}: unknown key {key}. Every key must already exist in "
        f"configs/base/ -- check the spelling") from e
    except ConfigTypeError as e:
      key = getattr(e, "full_key", None) or ""
      raise ConfigError(f"{layer.source}: {str(e).splitlines()[0]}" + (f" (at {key})" if key else "")) from e
    except OmegaConfBaseException as e:
      raise ConfigError(f"{layer.source}: {e}") from e
    _open(cfg)
    for leaf in leaves:
      provenance.setdefault(leaf, []).append(layer.source)

  # -- 4. finish ---------------------------------------------------------------
  OmegaConf.set_struct(cfg, False)
  for map_path in COMPONENT_MAPS:
    node = _cfg_select(cfg, map_path)
    if node is not _MISSING:
      OmegaConf.update(cfg, map_path, component_list(node, map_path), merge=False)
  _validate(cfg)

  commit, dirty = _git_state()
  composition = Composition(
    profile=profile, configs=list(configs), groups=dict(choices),
    aliases={k: v for k, v in (aliases or {}).items() if v is not None},
    overrides=list(overrides), config_dirs=[str(d) for d in config_dirs],
    git_commit=commit, git_dirty=dirty,
  )
  cfg.composition = composition.to_dict()
  return Composed(
    cfg=cfg, provenance=provenance, choices=dict(choices), choice_sources=choice_sources,
    layers=[layer.source for layer in layers], composition=composition,
  )
