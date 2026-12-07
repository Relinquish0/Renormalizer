"""Exercise root-plan broadcast with deliberately different process hash seeds."""
import os,sys
rank=int(os.environ.get('OMPI_COMM_WORLD_RANK','0'))
os.environ['PYTHONHASHSEED']=str(31+271*rank)
os.execv(sys.executable,[sys.executable,'-u',*sys.argv[1:]])
