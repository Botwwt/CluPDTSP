"""Train the native N2S PDTSP policy and record feasible best-so-far tours."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baselines import UPSTREAM, upstream_imports
from instances import generate, synthetic_set
from neural import dataset_arguments, evaluation_arguments, hardware, run_evaluation, train_with_resources


def import_n2s(upstream):
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    upstream_imports(upstream, "PDP-N2S")
    from agent.ppo import PPO
    from options import get_options
    from problems.problem_pdtsp import PDTSP
    from run import run

    return PPO, get_options, PDTSP, run


def train(args, device):
    PPO, get_options, problem, run = import_n2s(args.upstream)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    resume = args.resume.resolve() if args.resume else None
    if any(out.iterdir()) and resume is None:
        raise FileExistsError(f"N2S run directory is not empty: {out}")
    options = ["--problem", "pdtsp", "--graph_size", str(args.size),
               "--no_DDP", "--no_tb", "--no_progress_bar", "--init_val_met", "random",
               "--batch_size", str(args.batch_size), "--epoch_size", str(args.epoch_size),
               "--epoch_end", str(args.epochs), "--T_train", str(args.train_iterations),
               "--seed", str(args.seed), "--checkpoint_epochs", str(args.checkpoint_interval),
               "--val_size", str(args.validation_count), "--val_batch_size", str(args.batch_size),
               "--val_dataset", "shared-validation.pdp", "--val_m", "1",
               "--T_max", str(args.validation_iterations)]
    if resume:
        if resume.parent != out or not resume.stem.startswith("epoch-"):
            raise ValueError("Resume from an epoch checkpoint in this run directory")
        options += ["--resume", resume.as_posix()]
    if device.type == "cpu":
        options.append("--no_cuda")
    opts = get_options(options)
    opts.save_dir = str(out)
    config = dict(method="N2S", variant="full", distribution=args.distribution, size=args.size,
                  seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  epoch_size=args.epoch_size, iterations=args.train_iterations,
                  validation_count=args.validation_count, validation_iterations=args.validation_iterations,
                  init_val_met=opts.init_val_met, upstream_commit=UPSTREAM["PDP-N2S"][1],
                  hardware=hardware(device))
    path = out / "run_config.json"
    if resume:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in config.items() if key != "hardware"):
            raise ValueError("Resume must use the original N2S configuration")
    else:
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    epoch = int(resume.stem.split("-")[1]) + 1 if resume else 0

    def shared_dataset(filename=None, size=20, num_samples=10_000):
        nonlocal epoch
        if filename is not None:
            xy = synthetic_set(args.distribution, size, num_samples, "validation")
        else:
            # Native validation follows the checkpoint and consumes random draws.
            # Use the same epoch stream after an interruption as in a continuous run.
            epoch_seed = args.seed * 100_003 + epoch + 1
            torch.manual_seed(epoch_seed)
            random.seed(epoch_seed)
            rng = np.random.default_rng([args.seed, size, epoch + 1])
            xy = generate(rng, num_samples, size, args.distribution)
            epoch += 1
        return [{"coordinates": item} for item in torch.from_numpy(xy)]

    native_save = PPO.save

    def save_atomically(agent, current_epoch):
        with TemporaryDirectory(prefix=".checkpoint-", dir=out) as temporary:
            agent.opts.save_dir = temporary
            try:
                native_save(agent, current_epoch)
            finally:
                agent.opts.save_dir = str(out)
            name = f"epoch-{current_epoch}.pt"
            (Path(temporary) / name).replace(out / name)

    problem.make_dataset = staticmethod(shared_dataset)
    PPO.save = save_atomically
    run(opts)


def closed_routes(successors):
    batch, width = successors.shape
    route = successors.new_zeros((batch, width + 1))
    for i in range(1, width + 1):
        route[:, i:i + 1] = successors.gather(1, route[:, i - 1:i])
    return route


def evaluate(args, device):
    PPO, get_options, PDTSP, _ = import_n2s(args.upstream)
    config = json.loads((args.checkpoint.parent / "run_config.json").read_text(encoding="utf-8"))
    if args.checkpoint.name != f"epoch-{config['epochs'] - 1}.pt":
        raise ValueError("Evaluation requires the final N2S checkpoint")
    if args.lilim_archive or (args.size, args.distribution) != (config["size"], config["distribution"]):
        raise ValueError("Use the size- and distribution-matched N2S checkpoint")
    options = ["--problem", "pdtsp", "--graph_size", str(config["size"]),
               "--eval_only", "--no_DDP", "--no_tb", "--no_progress_bar", "--no_saving",
               "--init_val_met", config["init_val_met"], "--val_m", "1", "--T_max", str(max(args.budgets))]
    if device.type == "cpu":
        options.append("--no_cuda")
    opts = get_options(options)
    opts.device = device
    problem = PDTSP(config["size"], opts.init_val_met)
    agent = PPO(problem.NAME, problem.size, opts)
    agent.load(str(args.checkpoint))
    agent.eval()
    native_step = problem.step
    budgets = frozenset(args.budgets)
    with args.checkpoint.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()

    def decoder(coords):
        incumbent = None
        step = 0
        snapshots = {}

        def track(batch, state, action, previous, history):
            nonlocal incumbent, step
            if incumbent is None:
                incumbent = state.clone()
            result = native_step(batch, state, action, previous, history)
            new_state, _, costs, _ = result
            previous_best = previous.view(len(state), -1)[:, -1]
            improved = costs[:, 0] < previous_best
            incumbent = torch.where(improved[:, None], new_state, incumbent)
            step += 1
            if step in budgets:
                snapshots[step] = incumbent.clone()
            return result

        problem.step = track
        try:
            _, _, best_history, _ = agent.rollout(problem, 1, {"coordinates": coords}, do_sample=True)
        finally:
            problem.step = native_step
        if snapshots.keys() != budgets:
            raise RuntimeError("N2S did not visit all requested budgets")
        return {budget: (best_history[:, budget], closed_routes(state))
                for budget, state in snapshots.items()}

    run_evaluation(args, device, config, decoder, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--upstream", type=Path, default=Path("upstream"))
    sub = parser.add_subparsers(dest="action", required=True)
    training = sub.add_parser("train")
    dataset_arguments(training)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--epochs", type=int, default=200)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--epoch-size", type=int, default=2048)
    training.add_argument("--train-iterations", type=int, default=250)
    training.add_argument("--validation-count", type=int, default=128)
    training.add_argument("--validation-iterations", type=int, default=250)
    training.add_argument("--checkpoint-interval", type=int, default=10)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--resume", type=Path)
    evaluation = sub.add_parser("evaluate")
    evaluation_arguments(evaluation)
    evaluation.set_defaults(budgets=[1000, 2000, 3000])
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.size < 4 or args.size % 2:
        parser.error("Use positive batch size, threads and an even customer count of at least four")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.action == "train":
        if (args.epochs < 1 or args.epoch_size < args.batch_size or args.epoch_size % args.batch_size
                or args.train_iterations < 1 or args.validation_iterations < 1
                or not 1 <= args.validation_count <= 10_000 or args.checkpoint_interval < 1 or args.seed < 0):
            parser.error("Invalid N2S training configuration")
        train_with_resources(train, args, device, args.out)
    else:
        if min(args.budgets) < 1 or args.sample_chunk < 1 or args.warmup_batches < 0 or not 1 <= args.count <= 10_000:
            parser.error("Invalid N2S evaluation configuration")
        evaluate(args, device)


if __name__ == "__main__":
    main()
