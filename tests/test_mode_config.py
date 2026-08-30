import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.config import Config


class TestInferenceModeConfig(unittest.TestCase):
    def _config(self, **kwargs):
        fake_hf = SimpleNamespace(max_position_embeddings=4096)
        with patch("nanovllm.config.os.path.isdir", return_value=True), patch(
            "nanovllm.config.AutoConfig.from_pretrained", return_value=fake_hf
        ):
            return Config(model="/fake/model", **kwargs)

    def test_mode_resolution_from_legacy_flags(self):
        cfg = self._config(enable_heterogeneous=True, enable_speculative=False)
        self.assertEqual(cfg.inference_mode, "heter")

    def test_mode_derives_legacy_flags(self):
        cfg = self._config(inference_mode="spec", enable_heterogeneous=False)
        self.assertTrue(cfg.enable_heterogeneous)
        self.assertTrue(cfg.enable_speculative)


if __name__ == "__main__":
    unittest.main()
