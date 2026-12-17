from tools.audit_model import records,LOCAL_MODEL_PATH
from backend.services.train_gen2 import train
from pathlib import Path
from motionforge.core import dataset_signature
import argparse

if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--prepared",type=Path)
    args.add_argument("--signature")
    args.add_argument("--epochs",type=int,default=40)
    opts=args.parse_args()
    def report(progress,message):
        print(f"{progress:.1%} {message}",flush=True)
    data=records()
    if opts.signature and dataset_signature(data)!=opts.signature:
        raise ValueError("Dataset changed while starting training")
    stats=train(data,LOCAL_MODEL_PATH.with_name("gen2.npz"),report,opts.epochs,opts.prepared)
    print(stats)

