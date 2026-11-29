"""Load a saved component or the entire multiset on the CPU.

Example: python load_final.py result/latest/final_msttns --row 312
Full loading needs roughly 202 GiB RAM for the production tensor arrays.
"""
import os
os.environ.setdefault('RENO_NO_GPU','1')
os.environ.pop('RENO_FP32',None)
import sys
from pathlib import Path
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE/'source'))
sys.path.insert(0,str(CODE))
import argparse
import json
import checkpoint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--row',type=int,default=None)
    parser.add_argument('--all',action='store_true',help='Load every electronic component')
    parser.add_argument('--skip-hash',action='store_true',help='Skip full-file SHA256 verification')
    parser.add_argument('--physical-phase',action='store_true',help='Restore the removed reference-energy phase')
    args=parser.parse_args()
    manifest=checkpoint.read_manifest(args.directory)
    if args.all:
        state,info=checkpoint.load_multiset(args.directory,verify=not args.skip_hash,physical_phase=args.physical_phase)
        info.update(components=state.nset,nodes=len(state.node_list),tensor_bytes=sum(n.tensor.nbytes for n in state.node_list))
    else:
        row=manifest['config']['initial_site'] if args.row is None else args.row
        state,info=checkpoint.load_component(args.directory,row,verify=not args.skip_hash,physical_phase=args.physical_phase)
        info.update(nodes=len(state.node_list),tensor_bytes=sum(n.tensor.nbytes for n in state.node_list))
    print(json.dumps(info,indent=2))
    return state,info


if __name__=='__main__':main()
