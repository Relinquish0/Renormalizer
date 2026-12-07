"""Load an isolated MPI build without replacing an active baseline binary."""
import importlib.util
import sys
from pathlib import Path

def load(engine_library, repo):
    name='renormalizer._core._engine'
    if name in sys.modules:
        raise RuntimeError('Load the isolated engine before importing renormalizer')
    spec=importlib.util.spec_from_file_location(name,str(engine_library))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    import renormalizer
    name='renormalizer._core.mpi_ttns'
    spec=importlib.util.spec_from_file_location(name,str(Path(repo)/'renormalizer/_core/mpi_ttns.py'))
    facade=importlib.util.module_from_spec(spec);sys.modules[name]=facade;spec.loader.exec_module(facade)
    return module,facade
