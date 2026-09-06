"""File-driven engine configuration and profile resolution.

The dataclass remains the runtime contract.  This module owns the user-facing
schema, TOML profiles, precedence rules, and serialization so Python and CLI
entry points resolve exactly the same effective values.
"""
from __future__ import annotations

import dataclasses
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from transformers import AutoConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "configs"
OPTIONS_PATH = CONFIG_ROOT / "options.toml"

# Values populated by model/tokenizer/runtime initialization rather than users.
DERIVED_FIELDS = frozenset({
    "model",
    "hf_config",
    "eos",
    "num_kvcache_blocks",
    "enable_heterogeneous",
    "enable_speculative",
    "cpu_expert_execution_enabled",
    "verify_cuda_graph_kt_hybrid",
})


@dataclass(frozen=True)
class OptionSpec:
    name: str
    type: str
    default: Any
    cli: str
    models: tuple[str, ...]
    choices: tuple[Any, ...] = ()
    minimum: int | float | None = None
    maximum: int | float | None = None


@dataclass(frozen=True)
class HardwareInfo:
    gpu_names: tuple[str, ...]
    gpu_memory_gib: tuple[float, ...]


@dataclass(frozen=True)
class Resolution:
    requested: str
    model_type: str
    profiles: tuple[str, ...]
    values: Mapping[str, Any]
    sources: Mapping[str, str]
    hardware: HardwareInfo

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "model_type": self.model_type,
            "profiles": list(self.profiles),
            "hardware": dataclasses.asdict(self.hardware),
            "values": dict(self.values),
            "sources": dict(self.sources),
        }


def load_option_specs(path: str | Path = OPTIONS_PATH) -> dict[str, OptionSpec]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    raw_options = data.get("options", {})
    specs: dict[str, OptionSpec] = {}
    for name, raw in raw_options.items():
        specs[name] = OptionSpec(
            name=name,
            type=str(raw["type"]),
            default=raw["default"],
            cli=str(raw["cli"]),
            models=tuple(str(item) for item in raw.get("models", ["*"])),
            choices=tuple(raw.get("choices", [])),
            minimum=raw.get("min"),
            maximum=raw.get("max"),
        )
    return specs


def user_config_fields(config_class: type | None = None) -> set[str]:
    if config_class is None:
        from nanovllm.config import Config
        config_class = Config
    return {field.name for field in dataclasses.fields(config_class)} - DERIVED_FIELDS


def detect_hardware() -> HardwareInfo:
    try:
        import torch
        if not torch.cuda.is_available():
            return HardwareInfo((), ())
        names: list[str] = []
        memory: list[float] = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            names.append(str(props.name))
            memory.append(float(props.total_memory) / (1024 ** 3))
        return HardwareInfo(tuple(names), tuple(memory))
    except (ImportError, RuntimeError):
        return HardwareInfo((), ())


def _profile_files() -> list[Path]:
    paths: list[Path] = []
    for directory in (CONFIG_ROOT / "models", CONFIG_ROOT / "experiments"):
        if directory.is_dir():
            paths.extend(sorted(directory.glob("*.toml")))
    return paths


def _read_profile(path: Path) -> dict[str, Any]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    profile = dict(raw.get("profile", {}))
    if not profile:
        raise ValueError(f"configuration profile has no [profile] table: {path}")
    profile["values"] = dict(raw.get("values", {}))
    profile["path"] = str(path)
    profile.setdefault("name", path.stem)
    profile.setdefault("base", "auto")
    return profile


def available_profiles() -> dict[str, Path]:
    profiles: dict[str, Path] = {}
    for path in _profile_files():
        profile = _read_profile(path)
        name = str(profile["name"])
        if name in profiles:
            raise ValueError(f"duplicate configuration profile name: {name}")
        profiles[name] = path
        profiles.setdefault(path.stem, path)
    return profiles


def _resolve_profile_path(requested: str) -> Path:
    candidate = Path(requested).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    profiles = available_profiles()
    if requested in profiles:
        return profiles[requested]
    choices = ", ".join(sorted(set(profiles)))
    raise ValueError(f"unknown configuration profile {requested!r}; available: {choices}")


def _model_type(model: str, hf_config: object | None) -> tuple[str, object]:
    loaded = hf_config or AutoConfig.from_pretrained(model)
    return str(getattr(loaded, "model_type", "")), loaded


def _matches_model(profile: Mapping[str, Any], model_type: str) -> bool:
    model_types = tuple(str(item) for item in profile.get("model_types", []))
    return bool(model_types) and model_type in model_types


def _hardware_errors(profile: Mapping[str, Any], hardware: HardwareInfo) -> list[str]:
    errors: list[str] = []
    pattern = str(profile.get("gpu_name_pattern", "") or "")
    min_memory = float(profile.get("min_gpu_memory_gib", 0.0) or 0.0)
    min_gpus = int(profile.get("min_gpu_count", 1) or 1)
    if len(hardware.gpu_names) < min_gpus:
        errors.append(f"requires at least {min_gpus} visible GPU(s)")
    if pattern and not any(re.search(pattern, name, re.IGNORECASE) for name in hardware.gpu_names):
        errors.append(f"requires a GPU name matching {pattern!r}")
    if min_memory and not any(value >= min_memory for value in hardware.gpu_memory_gib):
        errors.append(f"requires at least {min_memory:g} GiB on one visible GPU")
    return errors


def _auto_profile(model_type: str) -> dict[str, Any]:
    matches = []
    for path in (CONFIG_ROOT / "models").glob("*.toml"):
        profile = _read_profile(path)
        if _matches_model(profile, model_type):
            matches.append(profile)
    if not matches:
        raise ValueError(
            f"no automatic model profile for model_type={model_type!r}; "
            "select config='generic' explicitly"
        )
    if len(matches) != 1:
        names = ", ".join(str(item["name"]) for item in matches)
        raise ValueError(f"multiple automatic profiles match model_type={model_type!r}: {names}")
    return matches[0]


def _validate_value(spec: OptionSpec, value: Any) -> None:
    expected: dict[str, type | tuple[type, ...]] = {
        "bool": bool,
        "int": int,
        "float": (int, float),
        "str": str,
        "list[int]": list,
    }
    if spec.type not in expected:
        raise ValueError(f"unsupported option type {spec.type!r} for {spec.name}")
    if not isinstance(value, expected[spec.type]) or (spec.type == "int" and isinstance(value, bool)):
        raise TypeError(f"{spec.name} must be {spec.type}, got {type(value).__name__}")
    if spec.type == "list[int]" and any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        raise TypeError(f"{spec.name} must contain only integers")
    if spec.choices and value not in spec.choices:
        raise ValueError(f"{spec.name} must be one of {list(spec.choices)!r}, got {value!r}")
    if spec.minimum is not None and value < spec.minimum:
        raise ValueError(f"{spec.name} must be >= {spec.minimum}, got {value}")
    if spec.maximum is not None and value > spec.maximum:
        raise ValueError(f"{spec.name} must be <= {spec.maximum}, got {value}")


def resolve_config(
    model: str,
    config: str | Path = "auto",
    overrides: Mapping[str, Any] | None = None,
    *,
    hf_config: object | None = None,
    hardware: HardwareInfo | None = None,
) -> tuple[dict[str, Any], Resolution, object]:
    specs = load_option_specs()
    expected = user_config_fields()
    if set(specs) != expected:
        missing = sorted(expected - set(specs))
        extra = sorted(set(specs) - expected)
        raise RuntimeError(f"configuration schema mismatch: missing={missing}, extra={extra}")

    model_type, loaded_hf_config = _model_type(model, hf_config)
    detected = hardware or detect_hardware()
    requested = str(config)
    values = {name: spec.default for name, spec in specs.items()}
    sources = {name: "base" for name in specs}
    applied_profiles: list[str] = []

    explicit: dict[str, Any] | None = None
    if requested not in {"auto", "generic"}:
        explicit = _read_profile(_resolve_profile_path(requested))

    use_auto = requested == "auto" or (explicit is not None and explicit.get("base", "auto") == "auto")
    if use_auto:
        automatic = _auto_profile(model_type)
        errors = _hardware_errors(automatic, detected)
        if errors:
            raise ValueError(
                f"automatic profile {automatic['name']!r} does not match visible hardware: "
                + "; ".join(errors)
                + "; select config='generic' explicitly"
            )
        for name, value in automatic["values"].items():
            if name not in specs:
                raise ValueError(f"profile {automatic['name']!r} contains unknown option {name!r}")
            values[name] = value
            sources[name] = f"profile:{automatic['name']}"
        applied_profiles.append(str(automatic["name"]))

    if explicit is not None:
        allowed = tuple(str(item) for item in explicit.get("model_types", []))
        if allowed and model_type not in allowed:
            raise ValueError(
                f"profile {explicit['name']!r} does not apply to model_type={model_type!r}; "
                f"allowed={list(allowed)!r}"
            )
        errors = _hardware_errors(explicit, detected)
        if errors:
            raise ValueError(f"profile {explicit['name']!r} does not match visible hardware: " + "; ".join(errors))
        for name, value in explicit["values"].items():
            if name not in specs:
                raise ValueError(f"profile {explicit['name']!r} contains unknown option {name!r}")
            values[name] = value
            sources[name] = f"profile:{explicit['name']}"
        applied_profiles.append(str(explicit["name"]))

    for name, value in (overrides or {}).items():
        if name not in specs:
            raise TypeError(f"unknown engine configuration override: {name}")
        values[name] = value
        sources[name] = "override"

    for name, value in values.items():
        _validate_value(specs[name], value)
        applies = specs[name].models
        active = True
        if name.startswith(("acceptance_predictor_", "acceptance_model_free_")):
            active = bool(values["acceptance_predictor_enabled"])
        elif name.startswith("draft_tpot_"):
            active = str(values["draft_stop_policy"]) == "tpot"
        if (
            applies != ("*",)
            and model_type not in applies
            and value != specs[name].default
            and active
        ):
            raise ValueError(f"{name} does not apply to model_type={model_type!r}")

    if (
        model_type == "deepseek_v2"
        and bool(values["acceptance_predictor_enabled"])
        and str(values["acceptance_predictor_kind"]) == "trained"
    ):
        raise ValueError(
            "the trained Qwen acceptance predictor does not apply to "
            "model_type='deepseek_v2'; select acceptance_predictor_kind='model_free'"
        )

    resolution = Resolution(
        requested=requested,
        model_type=model_type,
        profiles=tuple(applied_profiles),
        values=dict(values),
        sources=dict(sources),
        hardware=detected,
    )
    return values, resolution, loaded_hf_config


def build_config(model: str, config: str | Path = "auto", **overrides: Any):
    from nanovllm.config import Config
    hf_config = overrides.pop("hf_config", None)
    # Historical callers selected heter/spec with these flags.  They are
    # derived in the unified schema, but remain accepted as compatibility
    # inputs so Config's existing mode resolver can consume them.
    legacy_derived_inputs = {
        name: overrides.pop(name)
        for name in (
            "enable_heterogeneous",
            "enable_speculative",
            "cpu_expert_execution_enabled",
            "verify_cuda_graph_kt_hybrid",
        )
        if name in overrides
    }
    values, resolution, loaded_hf_config = resolve_config(
        model,
        config,
        overrides,
        hf_config=hf_config,
    )
    runtime_config = Config(
        model=model,
        hf_config=loaded_hf_config,
        **values,
        **legacy_derived_inputs,
    )
    effective_values = dict(resolution.values)
    effective_sources = dict(resolution.sources)
    for name, dependency in (
        ("verify_cuda_graph_bucket_steps", "max_draft_tokens"),
        ("kt_capture_bs", "verify_cuda_graph_bucket_steps"),
    ):
        requested_values = list(effective_values[name])
        normalized_values = sorted(set(requested_values))
        effective = list(getattr(runtime_config, name))
        reasons: list[str] = []
        if normalized_values != requested_values:
            reasons.append("normalization")
        if effective != normalized_values:
            reasons.append(dependency)
        if reasons:
            effective_values[name] = effective
            effective_sources[name] = effective_sources[name] + "".join(
                f"+derived:{reason}" for reason in reasons
            )
    resolution = Resolution(
        requested=resolution.requested,
        model_type=resolution.model_type,
        profiles=resolution.profiles,
        values=effective_values,
        sources=effective_sources,
        hardware=resolution.hardware,
    )
    return runtime_config, resolution


def dump_effective_config(resolution: Resolution, path: str | Path | None = None) -> str:
    def toml_value(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, str):
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'
        if isinstance(value, (int, float)):
            return repr(value)
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(toml_value(item) for item in value) + "]"
        raise TypeError(f"cannot serialize effective configuration value {value!r}")

    lines = [
        f"requested = {toml_value(resolution.requested)}",
        f"model_type = {toml_value(resolution.model_type)}",
        f"profiles = {toml_value(resolution.profiles)}",
        "",
        "[hardware]",
        f"gpu_names = {toml_value(resolution.hardware.gpu_names)}",
        f"gpu_memory_gib = {toml_value(resolution.hardware.gpu_memory_gib)}",
        "",
        "[values]",
    ]
    lines.extend(
        f"{name} = {toml_value(value)}"
        for name, value in sorted(resolution.values.items())
    )
    lines.extend(["", "[sources]"])
    lines.extend(
        f"{name} = {toml_value(source)}"
        for name, source in sorted(resolution.sources.items())
    )
    payload = "\n".join(lines) + "\n"
    if path is not None:
        Path(path).expanduser().write_text(payload, encoding="utf-8")
    return payload
