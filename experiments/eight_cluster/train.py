"""Train each policy from random initialization on the shared instance stream."""

import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import ttest_rel
import torch

from baselines import HeterAM, PomoPDP, UPSTREAM
from benchmark import BASELINES, CONSTRUCTORS, MAIN, MODEL_VARIANTS, SEEDS, TRAIN_EXAMPLES, digest, save_json
from instances import valid_length
from neural import _torch_save_atomic, hardware, train_with_resources
from policy_rollout import rollout


def make_constructor(config, upstream):
    method = config["method"]
    if method == "Heter":
        return HeterAM(upstream, layers=3)
    if method == "POMO":
        return PomoPDP(upstream, layers=6)
    from model import MultiClusterCAADRL

    return MultiClusterCAADRL(config["variant"])


@torch.inference_mode()
def validate_constructor(policy, validation, device):
    was_training = policy.training
    policy.eval()
    result = []
    for start in range(0, len(validation), 32):
        batch = np.array(validation[start:start + 32])
        coords = torch.from_numpy(batch).to(device)
        _, routes, _ = rollout(policy, coords, policy.encode(coords), 1, greedy=True)
        routes = routes[:, 0].cpu().numpy()
        result.extend(valid_length(case, route) for case, route in zip(batch, routes, strict=True))
    policy.train(was_training)
    return np.asarray(result)


def run_config(args, manifest):
    source = {"Heter": "Heter-AM", "POMO": "POMO", "NCS": "PDP-NCS", "N2S": "PDP-N2S"}.get(args.method)
    constructor = args.method in CONSTRUCTORS
    size = manifest["size"]
    batch = (8 if args.smoke else 512) if constructor else (4 if args.smoke else 128)
    epoch_size = batch if constructor else (8 if args.smoke else 2048)
    epochs = getattr(args, "search_epochs", None) or (1 if args.smoke else TRAIN_EXAMPLES // epoch_size)
    return dict(method=args.method, group=args.group, distribution=manifest["layout"], size=size,
                variant=args.variant, seed=args.seed, smoke=args.smoke, initialization="random",
                examples=epochs * epoch_size, batch_size=batch, epoch_size=epoch_size,
                microbatch=min(batch, 16 if size >= 120 else 32),
                epochs=epochs,
                train_iterations=None if constructor else (5 if args.smoke else 250),
                validation_iterations=None if constructor else (5 if args.smoke else 250),
                starts=min(size // 2, 40) if args.method in ("CAADRL", "POMO") else None,
                validation_examples=8 if args.smoke else 128,
                validation_interval=4 if constructor else 1,
                upstream_commit=UPSTREAM[source][1] if source else None,
                data_sha256=manifest["sha256"])


def checkpoint_boundary(step, config):
    return step == config["epochs"] or step % config["validation_interval"] == 0


def train_constructor(args, device, config, data, validation, out):
    checkpoint = out / "final.pt"
    torch.manual_seed(config["seed"])
    policy = make_constructor(config, args.upstream).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    baseline = deepcopy(policy).eval() if config["method"] == "Heter" else None
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("Constructor run has a different configuration")
        policy.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if baseline is not None:
            baseline.load_state_dict(state["baseline"])
        history = state["history"]

    def save(point):
        history.append(point)
        if "mean_validation_length" in point:
            save_json(out / "validation" / f"{point['examples']:06d}.json", point)
            state = dict(config=config, model=policy.state_dict(), optimizer=optimizer.state_dict(),
                         history=history, baseline=baseline.state_dict() if baseline is not None else None)
            _torch_save_atomic(state, checkpoint)
        print(json.dumps(point, allow_nan=False), flush=True)

    reference = validate_constructor(baseline, validation, device) if baseline is not None else None
    if not history:
        observed = reference if reference is not None else validate_constructor(policy, validation, device)
        save(dict(epoch=0, examples=0, mean_validation_length=float(observed.mean()), budget="Greedy"))

    for step in range(history[-1]["epoch"] + 1, config["epochs"] + 1):
        started = perf_counter()
        torch.manual_seed(config["seed"] * 100_003 + step)
        offset = (step - 1) * config["epoch_size"]
        batch = np.array(data[offset:offset + config["epoch_size"]])
        optimizer.zero_grad(set_to_none=True)
        train_mean = 0.0
        for start in range(0, len(batch), config["microbatch"]):
            coords = torch.from_numpy(batch[start:start + config["microbatch"]]).to(device)
            cache = policy.encode(coords)
            if baseline is None:
                pairs = config["size"] // 2
                starts = torch.randperm(pairs, device=device)[:config["starts"]] + 1
                costs, _, logp = rollout(policy, coords, cache, len(starts) + 1, starts=starts, training=True)
                center = costs.mean(dim=1, keepdim=True)
            else:
                costs, _, logp = rollout(policy, coords, cache, 1, training=True)
                with torch.no_grad():
                    center = rollout(baseline, coords, baseline.encode(coords), 1, greedy=True)[0]
            fraction = len(coords) / len(batch)
            (((costs - center).detach() * logp).mean() * fraction).backward()
            train_mean += fraction * float(costs.detach().mean())
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        point = dict(epoch=step, examples=step * config["epoch_size"], mean_training_length=train_mean,
                     update_seconds=perf_counter() - started)
        if checkpoint_boundary(step, config):
            observed = validate_constructor(policy, validation, device)
            point.update(mean_validation_length=float(observed.mean()), budget="Greedy")
            if reference is not None:
                change = observed - reference
                if change.mean() < 0 and ttest_rel(observed, reference, alternative="less").pvalue < 0.05:
                    baseline.load_state_dict(policy.state_dict())
                    reference = observed
                    point["updated_rollout_baseline"] = True
        save(point)
    return checkpoint


def train_search(args, device, config, data, validation, out):
    method = config["method"]
    if method == "NCS":
        from ncs import import_ncs

        agent_class, get_options, dataset_class, _, run = import_ncs(args.upstream)
    else:
        from n2s import import_n2s

        agent_class, get_options, dataset_class, run = import_n2s(args.upstream)
    existing = sorted(out.glob("epoch-*.pt"), key=lambda path: int(path.stem.split("-")[1]))
    initial = int(existing[-1].stem.split("-")[1]) + 1 if existing else 0
    final = out / f"epoch-{config['epochs'] - 1}.pt"
    if initial == config["epochs"]:
        return final
    options = ["--problem", "pdtsp", "--graph_size", str(config["size"]), "--no_DDP", "--no_tb",
               "--no_progress_bar", "--batch_size", str(config["batch_size"]), "--epoch_size",
               str(config["epoch_size"]), "--epoch_end", str(config["epochs"]), "--T_train",
               str(config["train_iterations"]), "--seed", str(config["seed"]), "--checkpoint_epochs", "5",
               "--val_size", str(len(validation)), "--val_batch_size", str(min(len(validation), 64)),
               "--val_dataset", "shared-validation.pdp", "--val_m", "1", "--T_max",
               str(config["validation_iterations"])]
    if method == "NCS":
        samples = "4" if args.smoke else "16"
        options += ["--shared_critic", "--inference_sample_size", samples, "--inference_sample_batch", samples]
    else:
        options += ["--init_val_met", "random"]
    if device.type == "cpu":
        options.append("--no_cuda")
    if existing:
        options += ["--resume", existing[-1].as_posix()]
    opts = get_options(options)
    opts.save_dir = str(out)
    epoch = initial

    def shared_dataset(filename=None, size=20, num_samples=10_000, offset=0, silence=False):
        nonlocal epoch
        if size != config["size"]:
            raise ValueError(f"Native loader requested PDP{size}, expected PDP{config['size']}")
        if filename is not None or silence:
            batch = validation[offset:offset + num_samples]
        else:
            start = epoch * config["epoch_size"]
            batch = data[start:start + num_samples]
            epoch += 1
        if len(batch) != num_samples:
            raise ValueError("Native loader exceeded the shared coordinate pool")
        return [{"coordinates": item} for item in torch.tensor(np.array(batch))]

    ppo = importlib.import_module("agent.ppo")
    metrics = importlib.import_module("agent.utils")
    native_validate = ppo.validate
    native_log = metrics.log_to_screen
    native_start = agent_class.start_training
    native_save = agent_class.save
    current_record = None
    staged = {}

    def capture_metrics(time_used, initial_cost, best, rewards, costs, search, **kwargs):
        if current_record is not None:
            current_record.update(mean_validation_length=float(best.mean()),
                                  initial_length=float(initial_cost.mean()), cases=len(best))
        native_log(time_used, initial_cost, best, rewards, costs, search, **kwargs)

    def with_validation(rank, problem, agent, val_dataset, tb_logger, *rest, **kwargs):
        nonlocal current_record
        step = 1 + int(kwargs.get("id_", kwargs.get("_id", -1)))
        current_record = dict(epoch=step, examples=step * config["epoch_size"], budget=config["validation_iterations"])
        inherited = random.getstate(), np.random.get_state()
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            try:
                torch.manual_seed(613883)
                random.seed(613883)
                np.random.seed(613883)
                native_validate(rank, problem, agent, val_dataset, tb_logger, *rest, **kwargs)
            finally:
                random.setstate(inherited[0])
                np.random.set_state(inherited[1])
        if current_record.get("cases") != len(validation):
            raise ValueError("Missing native validation metrics")
        save_json(out / "validation" / f"{current_record['examples']:06d}.json", current_record)
        print(json.dumps(current_record, allow_nan=False), flush=True)
        current_record = None
        if step in staged:
            staged.pop(step).replace(out / f"epoch-{step - 1}.pt")

    def start_training(agent, problem, val_dataset, tb_logger, *rest):
        if not existing:
            with_validation(0, problem, agent, val_dataset, tb_logger)
        return native_start(agent, problem, val_dataset, tb_logger, *rest)

    def stage_checkpoint(agent, current_epoch):
        with TemporaryDirectory(prefix=".checkpoint-", dir=out) as temporary:
            agent.opts.save_dir = temporary
            try:
                native_save(agent, current_epoch)
            finally:
                agent.opts.save_dir = str(out)
            name = f"epoch-{current_epoch}.pt"
            stage = out / f".{name}.pending"
            (Path(temporary) / name).replace(stage)
            staged[current_epoch + 1] = stage

    dataset_class.make_dataset = staticmethod(shared_dataset)
    metrics.log_to_screen = capture_metrics
    ppo.validate = with_validation
    agent_class.start_training = start_training
    agent_class.save = stage_checkpoint
    run(opts)
    if epoch != config["epochs"] or not final.is_file():
        raise RuntimeError("Search training did not reach its budget")
    return final


def run_training(args, device):
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    if manifest["group"] != args.group:
        raise ValueError("Training pool has the wrong group")
    config = run_config(args, manifest)
    for name in ("train.npy", "validation.npy"):
        if digest(args.data / name) != manifest["sha256"][name]:
            raise ValueError(f"Corrupt training pool: {name}")
    data = np.load(args.data / "train.npy", mmap_mode="r", allow_pickle=False)
    validation = np.load(args.data / "validation.npy", allow_pickle=False)[:config["validation_examples"]]
    if len(data) < config["examples"]:
        raise ValueError("Incomplete training pool")
    out = args.output.resolve()
    (out / "validation").mkdir(parents=True, exist_ok=True)
    config_path = out / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text("utf-8")) != config:
        raise ValueError("Existing run has a different configuration")
    save_json(config_path, config)
    print(json.dumps(config, allow_nan=False), flush=True)
    trainer = train_constructor if args.method in CONSTRUCTORS else train_search
    checkpoint = trainer(args, device, config, data, validation, out)
    expected = {offset * config["epoch_size"] for offset in range(config["epochs"] + 1)
                if checkpoint_boundary(offset, config)}
    if {int(path.stem) for path in (out / "validation").glob("*.json")} != expected:
        raise ValueError("Validation history is incomplete")
    save_json(out / "done.json", dict(checkpoint=checkpoint.name, sha256=digest(checkpoint),
                                     config=config, validation_points=len(expected), hardware=hardware(device)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("CAADRL", *BASELINES))
    parser.add_argument("group", choices=MAIN)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("variant", choices=MODEL_VARIANTS)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ncs-device-path", action="store_true")
    parser.add_argument("--search-epochs", type=int, help="Completed epochs for an NCS or N2S fit")
    args = parser.parse_args()
    if args.variant != "full" and args.method != "CAADRL":
        parser.error("Ablations apply only to CAADRL")
    if args.search_epochs is not None and (args.method not in ("NCS", "N2S") or args.smoke
                                           or not 1 <= args.search_epochs <= TRAIN_EXAMPLES // 2048):
        parser.error("The native search epoch budget must fit the shared training pool")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.ncs_device_path:
        if args.method != "NCS":
            parser.error("The GPU-resident native mask applies only to NCS")
        from ncs_device import prepare_upstream

        with TemporaryDirectory(prefix="ncs-device-") as temporary:
            args.upstream = prepare_upstream(args.upstream, temporary)
            save_json(args.output / "execution.json", dict(ncs_decoder="gpu-resident masks and tour positions"))
            train_with_resources(run_training, args, device, args.output)
    else:
        train_with_resources(run_training, args, device, args.output)


if __name__ == "__main__":
    main()
