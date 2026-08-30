from dataclasses import MISSING, fields
import tomllib
import pytest

from nanovllm.config import Config
from nanovllm.config.cli import build_parser, parse_and_resolve
from nanovllm.config.file_config import (
    DERIVED_FIELDS,
    HardwareInfo,
    load_option_specs,
    resolve_config,
    user_config_fields,
    build_config,
    dump_effective_config,
)


QWEN = "/data1/models/Qwen3-30B-A3B"


def test_schema_config_and_cli_user_fields_are_identical():
    specs = load_option_specs()
    expected = user_config_fields(Config)
    parser = build_parser()
    cli_dests = {
        action.dest
        for action in parser._actions
        if action.dest in expected
    }
    assert set(specs) == expected == cli_dests
    assert not (DERIVED_FIELDS & set(specs))
    assert len({spec.cli for spec in specs.values()}) == len(specs)


def test_schema_base_defaults_are_exact_dataclass_defaults():
    specs = load_option_specs()
    for field in fields(Config):
        if field.name not in specs:
            continue
        default = field.default
        if default is MISSING:
            default = field.default_factory()
        assert specs[field.name].default == default, field.name


def test_qwen_auto_profile_reproduces_3979ea5_defaults():
    hardware = HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,))
    values, resolution, _ = resolve_config(QWEN, "auto", hardware=hardware)
    assert resolution.profiles == ("qwen3-30b-a3b",)
    assert all(source == "base" for source in resolution.sources.values())
    assert values == {name: spec.default for name, spec in load_option_specs().items()}


def test_precedence_override_explicit_profile_auto_and_base(tmp_path):
    profile = tmp_path / "profile.toml"
    profile.write_text(
        """
[profile]
name = "precedence-test"
base = "auto"
model_types = ["qwen3_moe"]
[values]
max_draft_tokens = 6
engine_profile = true
""".strip(),
        encoding="utf-8",
    )
    values, resolution, _ = resolve_config(
        QWEN,
        profile,
        {"max_draft_tokens": 3},
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
    )
    assert values["max_draft_tokens"] == 3
    assert resolution.sources["max_draft_tokens"] == "override"
    assert values["engine_profile"] is True
    assert resolution.sources["engine_profile"] == "profile:precedence-test"
    assert resolution.sources["max_model_len"] == "base"


def test_auto_hardware_mismatch_requires_explicit_generic():
    mismatch = HardwareInfo(("NVIDIA GeForce RTX 3080",), (10.0,))
    with pytest.raises(ValueError, match="config='generic'"):
        resolve_config(QWEN, "auto", hardware=mismatch)
    values, resolution, _ = resolve_config(QWEN, "generic", hardware=mismatch)
    assert resolution.profiles == ()
    assert values["max_model_len"] == 4096


def test_model_applicability_rejects_qwen_predictor_on_deepseek():
    with pytest.raises(ValueError, match="does not apply"):
        resolve_config(
            "/data1/models/DeepSeek-V2-Lite",
            "generic",
            {"acceptance_predictor_enabled": True},
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
        )

    values, _, _ = resolve_config(
        "/data1/models/DeepSeek-V2-Lite",
        "generic",
        {"acceptance_predictor_enabled": False},
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
    )
    assert values["acceptance_predictor_enabled"] is False


def test_cli_alias_conflict_and_override(capsys):
    with pytest.raises(SystemExit):
        parse_and_resolve(
            ["--model", QWEN, "--config", "auto", "--optimized-config", "generic"]
        )
    _, resolution = parse_and_resolve(
        ["--model", QWEN, "--config", "auto", "--max-draft-tokens", "3"]
    )
    assert resolution.values["max_draft_tokens"] == 3
    assert resolution.sources["max_draft_tokens"] == "override"
    dumped = tomllib.loads(dump_effective_config(resolution))
    assert dumped["values"]["max_draft_tokens"] == 3
    assert dumped["sources"]["max_draft_tokens"] == "override"


def test_cli_parses_explicit_per_layer_slots():
    values = ",".join(["32", "36", "40", "42"] * 12)
    _, resolution = parse_and_resolve(
        [
            "--model",
            QWEN,
            "--config",
            "generic",
            "--heterogeneous-slots-per-layer-list",
            values,
        ]
    )
    assert resolution.values["heterogeneous_slots_per_layer_list"] == [
        32,
        36,
        40,
        42,
    ] * 12


def test_unknown_python_override_is_rejected():
    with pytest.raises(TypeError, match="unknown engine configuration override"):
        resolve_config(
            QWEN,
            "generic",
            {"not_an_engine_option": 1},
            hardware=HardwareInfo((), ()),
        )


def test_legacy_mode_flags_remain_accepted_by_python_api():
    config, _ = build_config(
        QWEN,
        config="generic",
        enable_heterogeneous=True,
        enable_speculative=False,
    )
    assert config.inference_mode == "heter"
    assert config.enable_heterogeneous is True
