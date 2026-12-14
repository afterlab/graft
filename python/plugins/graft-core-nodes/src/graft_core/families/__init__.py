"""Built-in model families, one sub-package each (`families/<family>/family.py` registers its `FamilySpec` and declares
its arch ids with `g.arch_spec`). Importing this package imports every sub-package's `family` module, so a new
family folder needs no edit here. SDXL and FLUX.1 stay in `graft_core.sdxl` and `graft_core.flux`.
"""

import importlib as _importlib
import pkgutil as _pkgutil

for _info in sorted(_pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if _info.ispkg:
        try:
            _importlib.import_module(f"{__name__}.{_info.name}.family")
        except ModuleNotFoundError as _err:
            if _err.name != f"{__name__}.{_info.name}.family":
                raise
