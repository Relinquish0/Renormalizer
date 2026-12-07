"""Load native compiler helpers alongside the archived reference namespace."""
import importlib.util,sys,types
from pathlib import Path

def load_native(engine_library,repo):
    # The reference's renormalizer package remains the only scientific Python
    # namespace. Compiler helpers use a separate package and contain no kernels.
    spec=importlib.util.spec_from_file_location('_engine',str(engine_library))
    core=importlib.util.module_from_spec(spec);sys.modules['_engine']=core;spec.loader.exec_module(core)
    sys.modules['renormalizer._core._engine']=core
    name='reno_cpp_bridge';package=types.ModuleType(name)
    package.__path__=[str(Path(repo)/'renormalizer/_core')];sys.modules[name]=package
    stub=types.ModuleType(name+'.engine');stub.require=lambda:core;sys.modules[name+'.engine']=stub
    spec=importlib.util.spec_from_file_location(name+'.mpi_mps',str(Path(repo)/'renormalizer/_core/mpi_mps.py'))
    facade=importlib.util.module_from_spec(spec);sys.modules[name+'.mpi_mps']=facade;spec.loader.exec_module(facade)
    return core,facade.NativeMpiMps
