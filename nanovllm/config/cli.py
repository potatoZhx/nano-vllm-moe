"""Generic CLI surface for the engine configuration schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nanovllm.config.file_config import (
    available_profiles,
    dump_effective_config,
    load_option_specs,
    resolve_config,
)


def _bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def _int_list(value: str | list[int]) -> list[int]:
    if isinstance(value, list):
        return value
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resolve nano-vllm-moe engine configuration")
    parser.add_argument("--model")
    parser.add_argument("--config")
    parser.add_argument(
        "--optimized-config",
        help="Compatibility alias for --config; the two options are mutually exclusive.",
    )
    parser.add_argument("--print-config-options", action="store_true")
    parser.add_argument(
        "--dump-effective-config",
        nargs="?",
        const="-",
        metavar="PATH",
        help="Write the resolved configuration as TOML, or print it when PATH is omitted.",
    )
    type_map: dict[str, Any] = {
        "bool": _bool,
        "int": int,
        "float": float,
        "str": str,
        "list[int]": _int_list,
    }
    for spec in load_option_specs().values():
        parser.add_argument(spec.cli, dest=spec.name, type=type_map[spec.type], default=argparse.SUPPRESS)
    return parser


def _options_payload() -> dict[str, Any]:
    specs = load_option_specs()
    return {
        "profiles": sorted(set(available_profiles())),
        "options": {
            name: {
                "type": spec.type,
                "default": spec.default,
                "cli": spec.cli,
                "models": list(spec.models),
                "choices": list(spec.choices),
                "min": spec.minimum,
                "max": spec.maximum,
            }
            for name, spec in specs.items()
        },
    }


def parse_and_resolve(argv: list[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config is not None and args.optimized_config is not None:
        parser.error("--config conflicts with compatibility alias --optimized-config")
    if args.print_config_options:
        return args, None
    if not args.model:
        parser.error("--model is required unless --print-config-options is used")
    requested = args.config or args.optimized_config or "auto"
    reserved = {
        "model", "config", "optimized_config", "print_config_options", "dump_effective_config"
    }
    overrides = {key: value for key, value in vars(args).items() if key not in reserved}
    _, resolution, _ = resolve_config(args.model, requested, overrides)
    return args, resolution


def main(argv: list[str] | None = None) -> int:
    args, resolution = parse_and_resolve(argv)
    if args.print_config_options:
        print(json.dumps(_options_payload(), indent=2, sort_keys=True))
        return 0
    if args.dump_effective_config:
        payload = dump_effective_config(
            resolution,
            None if args.dump_effective_config == "-" else Path(args.dump_effective_config),
        )
        if args.dump_effective_config == "-":
            print(payload, end="")
    return 0
