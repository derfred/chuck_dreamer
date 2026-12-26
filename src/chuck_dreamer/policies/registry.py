"""Import-path-plus-params construction.

Policies, leaders and perception modules are constructed from config by
import path. A spec is either a bare dotted path string —
``"pkg.mod:ClassName"`` or ``"pkg.mod.ClassName"`` — or a mapping
``{"target": <path>, "params": {...}}``. Extra keyword arguments passed by
the caller (e.g. a resolved ``cfg``) are merged on top of ``params``.
"""

from __future__ import annotations

import importlib
import inspect
import re
from typing import Any, Mapping

from omegaconf import OmegaConf


# Short names for the bundled policies: --policy accepts them, and recordings
# are named after them.
POLICY_SHORTHANDS = {
  "go_to_pose":   "chuck_dreamer.policies.sources:GoToPose",
  "sine_sweep":   "chuck_dreamer.policies.sources:SineSweep",
  "manual":       "chuck_dreamer.policies.sources:ManualPolicy",
  "poses":        "chuck_dreamer.policies.sources:PoseSequence",
  "figure_eight": "chuck_dreamer.policies.sources:FigureEight",
}


def import_symbol(path: str) -> Any:
  """Resolve a dotted ``"pkg.mod:name"`` or ``"pkg.mod.name"`` to an object."""
  if ":" in path:
    module_name, _, attr = path.partition(":")
  else:
    module_name, _, attr = path.rpartition(".")
  if not module_name or not attr:
    raise ValueError(
      f"invalid import path {path!r}; expected 'pkg.mod:Name' or 'pkg.mod.Name'")
  module = importlib.import_module(module_name)
  try:
    return getattr(module, attr)
  except AttributeError as exc:
    raise ValueError(f"{module_name!r} has no attribute {attr!r}") from exc


def construct(spec: Mapping[str, Any] | str, **extra_kwargs: Any) -> Any:
  """Construct an object from a registry ``spec`` plus caller kwargs.

  ``spec`` is a path string or a mapping with ``target`` (required) and
  optional ``params``. ``extra_kwargs`` override matching keys in ``params``.
  """
  if isinstance(spec, str):
    target, params = spec, {}
  elif isinstance(spec, Mapping):
    if "target" not in spec:
      raise ValueError(f"registry spec is missing 'target': {dict(spec)!r}")
    target = spec["target"]
    params = dict(spec.get("params") or {})
  else:
    raise TypeError(f"registry spec must be a string or mapping, got {type(spec)}")

  factory = import_symbol(target)
  return factory(**{**params, **extra_kwargs})


def component_name(target: str, shorthands: Mapping[str, str]) -> str:
  """The CLI shorthand for ``target`` if it has one, else its class name in snake_case (``my.mod:PickCube`` -> ``pick_cube``)."""
  for short, path in shorthands.items():
    if path == target:
      return short
  cls = re.split(r"[:.]", target)[-1]
  return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", cls).lower()


def registry_spec(node) -> dict[str, Any]:
  """Coerce a ``{target, params}`` config node to a plain registry spec.

  Accepts the shorthand where the node is just the import-path string, so
  ``policy: "pkg.mod:Thing"`` and the mapping form both construct.
  """
  if isinstance(node, str):
    return {"target": node, "params": {}}
  if node is None or node.get("target") is None:
    raise ValueError(
      "policies.policy needs a 'target' import path, e.g. "
      "'chuck_dreamer.policies.sources:SineSweep'")
  return {"target": str(node.target), "params": params_dict(node.get("params"))}


def accepted_params(factory, params: dict[str, Any], target: str) -> dict[str, Any]:
  """``params`` filtered to the keyword arguments ``factory`` actually accepts.

  A factory taking ``**kwargs`` accepts everything, so nothing is dropped there.
  """
  try:
    sig = inspect.signature(factory)
  except (TypeError, ValueError):
    return params  # not introspectable; let the constructor speak for itself
  if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
    return params
  accepted = {
    name for name, p in sig.parameters.items()
    if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
  }
  unknown = sorted(set(params) - accepted)
  if unknown:
    raise ValueError(
      f"{target} does not take the params {unknown} (it takes {sorted(accepted)}); "
      "check policies.policy.params for typos")
  return params


def params_dict(params_cfg) -> dict[str, Any]:
  """Coerce a registry-spec ``params`` config node to a plain str-keyed dict."""
  raw = (
    OmegaConf.to_container(params_cfg, resolve=True)
    if OmegaConf.is_config(params_cfg) else (params_cfg or {})
  )
  return {str(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}
