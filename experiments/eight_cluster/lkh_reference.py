"""Run the native LKH-3 PDTSP solver on the existing matched reference cases."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from subprocess import PIPE, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from instances import instance_hash, synthetic_set, valid_length


SCALE=1_000_000
LIMIT=2
SEED=17
PARAMETERS="""PROBLEM_FILE = case.pdtsp
OUTPUT_TOUR_FILE = case.tour
INITIAL_TOUR_FILE = initial.tour
SUBGRADIENT = NO
RUNS = 1
SEED = 17
PRECISION = 1
MAX_TRIALS = 100000
TIME_LIMIT = 2
TRACE_LEVEL = 1
"""


def encode(case, xy):
    matrix=np.rint(SCALE*np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)).astype(np.int64)
    assert matrix.max()<1_000_000_000
    n=(len(xy)-1)//2
    data=[f"NAME: {case}","TYPE: PDTSP",f"DIMENSION: {len(xy)}",f"CAPACITY: {n}",
          "VEHICLES: 1","EDGE_WEIGHT_TYPE: EXPLICIT","EDGE_WEIGHT_FORMAT: FULL_MATRIX","EDGE_WEIGHT_SECTION"]
    data.extend(" ".join(map(str,row)) for row in matrix)
    data.extend(["DEPOT_SECTION","1","-1","PICKUP_AND_DELIVERY_SECTION","1 0 0 1000000000 0 0 0"])
    data.extend(f"{i+1} 1 0 1000000000 0 0 {i+n+1}" for i in range(1,n+1))
    data.extend(f"{i+1} -1 0 1000000000 0 {i-n+1} 0" for i in range(n+1,2*n+1))
    data.append("EOF")
    return "\n".join(data)+"\n",matrix


def checked_objective(log, case):
    cost = re.search(r"\bCost\.min\s*=\s*(?:(\d+)_)?(\d+)", log)
    penalty = re.search(r"\bPenalty\.min\s*=\s*(\d+)", log)
    if penalty is None or int(penalty[1]) != 0:
        raise ValueError(f"{case}: LKH-3 did not report zero PDTSP penalty")
    if cost is None or int(cost[1] or 0) != 0:
        raise ValueError(f"{case}: Invalid LKH-3 objective summary")
    return int(cost[2])


def read_tour(path):
    text=path.read_text("ascii",errors="replace")
    section=text.split("TOUR_SECTION",1)[1].split()
    end=section.index("-1")
    route=[int(v)-1 for v in section[:end]]
    if route[-1]==0 and route.count(0)==2:
        route.pop()
    depot=route.index(0)
    return route[depot:]+route[:depot]+[0]


def peak_memory(process):
    import sys
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in (
                "PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage",
            )]
    counters=Counters()
    counters.cb=ctypes.sizeof(counters)
    result=ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(int(process._handle)),ctypes.byref(counters),counters.cb,
    )
    return int(counters.PeakWorkingSetSize) if result else None


def solve(binary, job):
    group,case,xy,stamp=job
    problem,matrix=encode(case,xy)
    with TemporaryDirectory(prefix="pdtsp-lkh-") as temp:
        folder=Path(temp)
        (folder/"case.pdtsp").write_text(problem,"ascii",newline="\n")
        available=set(range(1,len(xy)))
        n=(len(xy)-1)//2
        init=[0]
        while available:
            current=init[-1]
            eligible=(j for j in available if j<=n or j-n not in available)
            nxt=min(eligible,key=lambda j:(matrix[current,j],j))
            init.append(nxt)
            available.remove(nxt)
        assert valid_length(xy,init+[0])>0
        tour_header=f"NAME: Initial\nTYPE: TOUR\nDIMENSION: {len(xy)}\nTOUR_SECTION\n"
        init_file=tour_header+"\n".join(str(i+1) for i in init)+"\n-1\nEOF\n"
        (folder/"initial.tour").write_text(init_file,"ascii",newline="\n")
        (folder/"case.par").write_text(PARAMETERS,"ascii",newline="\n")
        begin=perf_counter()
        with Popen([str(binary),"case.par"],cwd=folder,stdout=PIPE,stderr=PIPE,
                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as process:
            try:
                stdout,stderr=process.communicate(timeout=30)
            except TimeoutExpired:
                process.kill()
                process.communicate()
                raise
            wall=perf_counter()-begin
            peak=peak_memory(process)
        log=(stdout+stderr).decode("utf-8",errors="replace")
        if process.returncode!=0 or not (folder/"case.tour").is_file():
            raise ValueError(f"{case}: LKH failed ({process.returncode})\n{log[-900:]}")
        route=read_tour(folder/"case.tour")
    length=valid_length(xy,route)
    scaled=int(matrix[np.asarray(route[:-1]),np.asarray(route[1:])].sum())
    if checked_objective(log, case) != scaled:
        raise ValueError(f"{case}: LKH-3 objective disagrees with the checked route")
    measurements=re.findall(r"Time\s*=\s*([\d.]+)\s*sec",log)
    return dict(group=group,case_id=case,method="LKH-3",instance_sha256=stamp,canonical_route=route,length=length,
                budget=-1,search_budget_ms=LIMIT*1000,seed=SEED,scale=SCALE,matrix_objective=scaled,
                search_cpu_seconds=float(measurements[-1]) if measurements else None,wall_seconds=wall,peak_rss_bytes=peak,
                worker_cpu="Intel Core i9-13900KF",version="3.0.6",solver_stdout=log)


def jobs(reference,public):
    required=list(map(json.loads,reference.read_bytes().splitlines()))
    xy_public={(r["group"],r["case"]):np.asarray(r["points"],dtype=np.float64)
               for r in map(json.loads,public.read_bytes().splitlines())}
    xy_synth={f"{d}-{n:03d}":synthetic_set(d,n,16).astype(np.float64)
              for d in ("clustered","uniform") for n in (10,20,40,80)}
    for r in required:
        g,c=r["group"],r["case_id"]
        xy=xy_public[g,c] if g in ("lilim-100","lilim-200") else xy_synth[g][int(c.rsplit("-",1)[1])]
        assert instance_hash(xy)==r["instance_sha256"]
        yield g,c,xy,r["instance_sha256"]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--reuse",type=Path)
    p.add_argument("--public-inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--case",nargs="+")
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    binary=a.binary.resolve(strict=True)
    tasks=[j for j in jobs(a.reference,a.public_inputs) if not a.case or j[1] in a.case]
    assert len(tasks)==(len(a.case) if a.case else 244)
    with binary.open("rb") as f:
        stamp=file_digest(f,"sha256").hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".partial")
    reused = {} if a.reuse is None else {
        (r["group"],r["case_id"]):r for r in map(json.loads,a.reuse.read_bytes().splitlines())
    }
    def evaluate(job):
        group,case,xy,instance = job
        key=group,case
        if key not in reused:
            return solve(binary,job)
        row=reused[key]
        assert row["binary_sha256"]==stamp and row["instance_sha256"]==instance
        assert abs(valid_length(xy,row["canonical_route"])-row["length"])<1e-8
        assert (row["search_budget_ms"],row["version"],row["seed"])==(LIMIT*1000,"3.0.6",SEED)
        return row

    with tmp.open("w",encoding="utf-8",newline="\n") as out, ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,r in enumerate(pool.map(evaluate,tasks),1):
            r["binary_sha256"]=stamp
            out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
            out.flush()
            if i%16==0 or i==len(tasks):
                print(f"LKH-3 feasible tours {i}/{len(tasks)}",flush=True)
    tmp.replace(a.out)


if __name__=="__main__":
    main()
