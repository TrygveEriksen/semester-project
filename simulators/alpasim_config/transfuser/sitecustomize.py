"""Runtime fix for AlpaSim's TransFuser plugin, installed into our driver image.

TrainingConfig.gpu_name (alpasim_transfuser/transfuser_impl.py) raises for
any GPU it doesn't list (e.g. "nvidia geforce rtx 5090"), and loading the
model reads it while parsing the checkpoint's training config, so inference
fails before it starts. It only picks training-time mixed-precision settings,
so treat unknown GPUs like its no-GPU case (""). Patched when the module is
imported, so the plugin source (mounted from the stock AlpaSim checkout)
stays untouched.
"""

import importlib.abc
import importlib.machinery
import sys

_TARGET = "alpasim_transfuser.transfuser_impl"


def _patch(module):
    original = module.TrainingConfig.gpu_name.fget

    def gpu_name(self):
        try:
            return original(self)
        except Exception as exc:
            if "Unknown GPU name" not in str(exc):
                raise
            return ""

    module.TrainingConfig.gpu_name = property(gpu_name)


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _patch(module)


class _PatchingFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _PatchingLoader(spec.loader)
        return spec


sys.meta_path.insert(0, _PatchingFinder())
