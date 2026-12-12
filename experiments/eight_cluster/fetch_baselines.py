"""Fetch the pinned source revisions for the four neural baselines."""

import argparse
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory

from baselines import UPSTREAM


def prepare_checkout(folder, name, expected):
    if not (folder / ".git").exists():
        raise ValueError(f"{folder} already exists and is not a baseline checkout")
    command = ["git", "-C", str(folder)]
    commit = check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    changes = set(check_output([*command, "diff", "HEAD", "--name-only"], text=True).splitlines())
    fixes = {}
    if name == "Heter-AM":
        fixes = {
            "utils/beam_search.py": "BatchBeam",
            "nets/attention_model.py": "AttentionModelFixed",
            "problems/tsp/state_tsp.py": "StateTSP",
            "problems/pdp/state_pdp.py": "StatePDP",
            "problems/op/state_op.py": "StateOP",
            "problems/pctsp/state_pctsp.py": "StatePCTSP",
            "problems/vrp/state_cvrp.py": "StateCVRP",
            "problems/vrp/state_sdvrp.py": "StateSDVRP",
        }
    if commit != expected or not changes.issubset(fixes):
        raise ValueError(f"{folder} must be a clean checkout of {expected}")
    # Current Python releases reject the upstream NamedTuple __class__ cells.
    # Preserve the original tuple indexing behavior.
    for relative, class_name in fixes.items():
        original = check_output([*command, "show", f"HEAD:{relative}"], encoding="utf-8")
        old = f"return super({class_name}, self).__getitem__(key)"
        if original.count(old) != 1:
            raise ValueError(f"Unexpected tuple indexing in {folder / relative}")
        compatible = original.replace(old, "return tuple.__getitem__(self, key)")
        source = folder / relative
        current = source.read_text(encoding="utf-8")
        if current == original:
            source.write_text(compatible, encoding="utf-8")
        elif current != compatible:
            raise ValueError(f"Unexpected local changes in {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    root = args.upstream.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in UPSTREAM.items():
        destination = root / name
        if not destination.exists():
            with TemporaryDirectory(prefix=f".{name}-", dir=root) as staging:
                checkout = Path(staging) / "source"
                run(["git", "init", "--quiet", str(checkout)], check=True)
                command = ["git", "-C", str(checkout)]
                run([*command, "remote", "add", "origin", url], check=True)
                run([*command, "fetch", "--quiet", "--depth", "1", "origin", commit], check=True)
                run([*command, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
                prepare_checkout(checkout, name, commit)
                checkout.rename(destination)
        else:
            prepare_checkout(destination, name, commit)
        print(f"{name}: {commit}", flush=True)


if __name__ == "__main__":
    main()
