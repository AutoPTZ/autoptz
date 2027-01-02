"""CoreML compute-unit selection (AUTOPTZ_COREML_UNITS).

Lets an Intel + AMD Mac (e.g. iMac Pro Xeon + Vega) verify/force whether CoreML
uses the discrete GPU or silently falls back to the CPU.
"""

from __future__ import annotations

from autoptz.engine.runtime.inference import EP, _coreml_compute_units, _provider_options


class TestCoreMLCacheUnderModelServerProcess:
    """Keep older spawned runtimes isolated from the compiled model cache."""

    def test_cache_dir_present_for_shared_in_process(self, monkeypatch):
        monkeypatch.delenv("AUTOPTZ_PROCESS_PER_CAMERA", raising=False)
        monkeypatch.delenv("AUTOPTZ_MODEL_SERVER", raising=False)
        opts = _provider_options(EP.COREML, None)
        assert "ModelCacheDirectory" in opts
        assert opts["ModelFormat"] == "MLProgram"

    def test_versioned_cache_reused_for_supported_server(self, monkeypatch, tmp_path):
        from autoptz.engine.runtime import inference

        monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", "1")
        monkeypatch.setattr(inference.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(inference.ort, "__version__", "1.32.0")
        monkeypatch.setattr(inference, "_cache_dir", lambda key: str(tmp_path / key))
        opts = _provider_options(EP.COREML, None)
        assert opts["ModelCacheDirectory"] == str(tmp_path / "coreml_cache" / "ort-1.32.0")

    def test_cache_dir_omitted_under_model_server_process(self, monkeypatch):
        monkeypatch.setattr("autoptz.engine.runtime.inference.ort.__version__", "1.24.1")
        monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", "1")
        opts = _provider_options(EP.COREML, None)
        assert "ModelCacheDirectory" not in opts
        # Still routes to the Neural Engine / GPU — only the on-disk cache is dropped.
        assert opts["ModelFormat"] == "MLProgram"


class TestCoreMLComputeUnits:
    def test_default_is_all(self, monkeypatch):
        monkeypatch.delenv("AUTOPTZ_COREML_UNITS", raising=False)
        assert _coreml_compute_units() == "ALL"

    def test_explicit_cpu_only(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_COREML_UNITS", "CPUOnly")
        assert _coreml_compute_units() == "CPUOnly"

    def test_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_COREML_UNITS", "cpuandgpu")
        assert _coreml_compute_units() == "CPUAndGPU"

    def test_invalid_falls_back_to_all(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_COREML_UNITS", "turbo")
        assert _coreml_compute_units() == "ALL"
