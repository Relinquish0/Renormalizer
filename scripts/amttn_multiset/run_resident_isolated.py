"""Run the existing resident control against an isolated optional MPI build."""
import argparse,runpy,sys
from pathlib import Path
from mpi_loader import load
p=argparse.ArgumentParser(add_help=False);p.add_argument('--engine',type=Path,required=True)
p.add_argument('--repo',type=Path,required=True)
args,remaining=p.parse_known_args();load(args.engine,args.repo)
script=args.repo/'scripts/amttn_multiset/run_sharded.py'
sys.argv=[str(script)]+remaining;runpy.run_path(str(script),run_name='__main__')
