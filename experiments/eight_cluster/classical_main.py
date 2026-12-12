"""Complete missing classical runs on the canonical synthetic test cases."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform

import numpy as np

from instances import instance_hash, synthetic_set, valid_length


GROUPS=tuple(f"{d}-{n:03d}" for d in ("clustered","uniform") for n in (10,20,40,80))
START=16
TOTAL=10000
SHARD=512
CHUNKS=(TOTAL-START+SHARD-1)//SHARD
LIMITS={"LKH-3":2000,"OR-Tools":2500}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def cpu_name():
    cpu=Path("/proc/cpuinfo")
    if cpu.is_file():
        for line in cpu.read_text("utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":",1)[1].strip()
    return platform.processor()


def one(method,binary,binary_hash,cpu,group,item):
    index,xy=item
    case=f"{group}-{index:05d}"
    xy=xy.astype(np.float64,copy=False)
    stamp=instance_hash(xy)
    if method=="LKH-3":
        from lkh_reference import solve
        row=solve(binary,(group,case,xy,stamp))
        summary=[line for line in row["solver_stdout"].splitlines()
                 if line.lstrip().startswith(("Cost.min","Penalty.min","Time","Run","LKH"))]
        row.update(binary_sha256=binary_hash,solver_stdout="\n".join(summary))
    else:
        import ortools
        from reference import solve
        assert ortools.__version__=="9.14.6206"
        route,length,lower,elapsed,status=solve(xy,LIMITS[method])
        row=dict(group=group,case_id=case,method=method,instance_sha256=stamp,
                 canonical_route=route,length=length,lower_bound=lower,wall_seconds=elapsed,
                 routing_status=status,ortools_version=ortools.__version__,search_budget_ms=LIMITS[method])
    row.update(worker_cpu=cpu,platform=platform.platform(),customers=len(xy)-1,
               provenance="full-alignment Linux run")
    return index,row


def verify(row,group,i,xy,method):
    assert row["group"]==group and row["method"]==method
    assert row["case_id"]==f"{group}-{i:05d}"
    assert row["instance_sha256"]==instance_hash(xy)
    assert row["search_budget_ms"]==LIMITS[method]
    assert abs(row["length"]-valid_length(xy,row["canonical_route"]))<1e-8


def records(path,allow_trailing=False):
    if not path.exists():
        return []
    if path.suffix==".gz":
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            return list(map(json.loads,stream))
    data=path.read_bytes().splitlines(keepends=True)
    if allow_trailing and data and not data[-1].endswith(b"\n"):
        with path.open("r+b") as handle:
            handle.truncate(sum(map(len,data[:-1])))
        data=data[:-1]
    return list(map(json.loads,data))


def solve_shard(args):
    group=GROUPS[args.task//CHUNKS]
    q=args.task%CHUNKS
    first=START+q*SHARD
    last=min(first+SHARD,TOTAL)
    distribution,n=group.split("-")
    points=synthetic_set(distribution,int(n))
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    base=f"{group}-{first:05d}"
    finished=root/f"{base}.jsonl.gz"
    journal=root/f"{base}.jsonl.part"
    completed={}
    source=finished if finished.exists() else journal
    for row in records(source,allow_trailing=True):
        i=int(row["case_id"].rsplit("-",1)[-1])
        assert first<=i<last and i not in completed
        verify(row,group,i,points[i],args.method)
        completed[i]=row
    if finished.exists():
        assert len(completed)==last-first
        return
    binary=args.binary.resolve() if args.binary else None
    binary_hash=digest(binary) if binary else None
    cpu=cpu_name()
    method=args.method
    pool=ThreadPoolExecutor if method=="LKH-3" else ProcessPoolExecutor
    pending=[i for i in range(first,last) if i not in completed]
    with pool(max_workers=args.workers) as workers,journal.open("a",encoding="utf-8",newline="\n") as out:
        futures=[workers.submit(one,method,binary,binary_hash,cpu,group,(i,points[i])) for i in pending]
        for future in as_completed(futures):
            i,row=future.result()
            assert i not in completed
            verify(row,group,i,points[i],method)
            completed[i]=row
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            out.flush()
            if len(completed)%64==0 or len(completed)==last-first:
                print(group,first,len(completed),"/",last-first,flush=True)
        os.fsync(out.fileno())
    assert set(completed)==set(range(first,last))
    temp=finished.with_suffix(".gz.partial")
    with gzip.GzipFile(temp,"wb",mtime=0,compresslevel=4) as stream:
        for i in range(first,last):
            stream.write((json.dumps(completed[i],separators=(",",":"),allow_nan=False)+"\n").encode())
    temp.replace(finished)
    assert len(records(finished))==last-first


def main(args):
    assert (args.binary is not None)==(args.method=="LKH-3")
    if args.smoke:
        for k in (10,80):
            for d in ("clustered","uniform"):
                xy=synthetic_set(d,k,1,split="validation")[0]
                group=f"{d}-{k:03d}"
                binary=args.binary.resolve() if args.binary else None
                binary_hash=digest(binary) if binary else None
                i,row=one(args.method,binary,binary_hash,cpu_name(),group,(0,xy))
                verify(row,group,i,xy,args.method)
                print("smoke",args.method,group,row["length"],row["wall_seconds"],flush=True)
    else:
        assert args.output is not None and 0<=args.task<len(GROUPS)*CHUNKS
        solve_shard(args)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("method",choices=tuple(LIMITS))
    p.add_argument("--binary",type=Path)
    p.add_argument("--task",type=int)
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--output",type=Path)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
