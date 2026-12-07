"""Run existing regressions against an isolated binary in the dev interpreter."""
import argparse
from pathlib import Path
from mpi_loader import load
p=argparse.ArgumentParser(add_help=False);p.add_argument('--engine',type=Path,required=True)
p.add_argument('--repo',type=Path,required=True);args,remaining=p.parse_known_args()
load(args.engine,args.repo)
import pytest
raise SystemExit(pytest.main(remaining))
