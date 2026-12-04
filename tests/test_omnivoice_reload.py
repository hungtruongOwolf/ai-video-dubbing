"""M19: a call whose params change the model (flashinfer) is never served by the model the
worker preloaded with the manifest's params."""

import sys
import types

import numpy as np

from dub.contracts.v1 import SynthReq
from dub.core.provider_api import RunCtx


class _FakeModel:
    loads: list[bool] = []

    def __init__(self):
        self.flashinfer = False
        self.device = "cpu"

    @classmethod
    def from_pretrained(cls, model, **kw):
        m = cls()
        cls.loads.append(m)
        return m

    def generate(self, text, num_step=16, duration=None, postprocess_output=True,
                 pad_duration=0.0, fade_duration=0.1):  # fmt: skip
        n = len(text) if isinstance(text, list) else 1
        return [np.zeros(2400, dtype=np.float32)] * n


def test_flashinfer_param_reloads_the_model(cfg, tmp_path, monkeypatch):
    from dub.providers import tts_omnivoice
    from dub.store import Workspace

    applied = []
    omni = types.ModuleType("omnivoice")
    omni.OmniVoice = _FakeModel
    fi = types.ModuleType("omnivoice.models.omnivoice_flashinfer")

    def apply_flashinfer(model):
        model.flashinfer = True
        applied.append(model)

    fi.apply_flashinfer = apply_flashinfer
    torch = types.ModuleType("torch")
    torch.float16 = "fp16"
    torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)
    torch.Generator = lambda device=None: types.SimpleNamespace(manual_seed=lambda s: None)
    stubs = {"omnivoice": omni, "omnivoice.models": types.ModuleType("m"),
             "omnivoice.models.omnivoice_flashinfer": fi, "torch": torch}  # fmt: skip
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(tts_omnivoice, "_install_sampler", lambda: None)
    monkeypatch.setattr("dub.providers.hub.snapshot", lambda repo, revision=None, **kw: repo)
    _FakeModel.loads = []

    m = cfg.providers["omnivoice"]
    tts = tts_omnivoice.OmniVoiceTTS(m)
    ws = Workspace.open(tmp_path / "ws")
    req = SynthReq(unit_id="u1", text="xin chào", lang="vi", speaker="S1", seed=0)

    def ctx(**params):
        # the plain model unless a call asks for FlashInfer, whatever the manifest's default
        return RunCtx(cas=ws.cas, manifest=m, params={**m.params, "flashinfer": False, **params},
                      prompts_dir=cfg.prompts_dir, log=lambda _: None)  # fmt: skip

    tts.run_batch("tts.synthesize", [req], ctx())  # the worker's preload: manifest params
    tts.run_batch("tts.synthesize", [req], ctx(num_step=8))  # a param of the call only
    assert len(_FakeModel.loads) == 1 and not applied
    tts.run_batch("tts.synthesize", [req], ctx(flashinfer=True))  # --param omnivoice.flashinfer
    assert len(_FakeModel.loads) == 2 and applied == [tts.model]
    tts.run_batch("tts.synthesize", [req], ctx(flashinfer=True))
    assert len(_FakeModel.loads) == 2
    tts.run_batch("tts.synthesize", [req], ctx())  # back: a plain model again
    assert len(_FakeModel.loads) == 3 and not tts.model.flashinfer
