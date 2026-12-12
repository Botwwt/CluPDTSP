"""Retrain and evaluate the pinned NCS implementation on the shared generator."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
import torch

from baselines import UPSTREAM, upstream_imports
from instances import generate, synthetic_set
from neural import dataset_arguments, evaluation_arguments, hardware, run_evaluation, train_with_resources


def import_ncs(upstream):
    # The legacy NCS TensorBoard dependency uses protobuf 3 generated classes.
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    upstream_imports(upstream, "PDP-NCS")
    from agent.ppo import PPO
    from options import get_options
    from problems.problem_pdp import PDP
    from problems.problem_pdtsp import PDTSP
    from run import run

    return PPO, get_options, PDP, PDTSP, run


def train(args, device):
    _, get_options, PDP, _, run = import_ncs(args.upstream)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    resume = args.resume.resolve() if args.resume else None
    if any(out.iterdir()) and resume is None:
        raise FileExistsError(f"Run directory is not empty: {out}")
    options = ["--problem", "pdtsp", "--graph_size", str(args.size),
               "--shared_critic", "--no_DDP", "--no_tb", "--no_progress_bar",
               "--batch_size", str(args.batch_size), "--epoch_size", str(args.epoch_size),
               "--epoch_end", str(args.epochs), "--T_train", str(args.train_iterations),
               "--seed", str(args.seed), "--checkpoint_epochs", str(args.checkpoint_interval),
               "--val_size", str(args.validation_count), "--val_batch_size", str(args.batch_size),
               "--val_dataset", "shared-validation.pdp", "--val_m", "1",
               "--inference_sample_size", str(args.validation_samples),
               "--inference_sample_batch", str(min(16, args.validation_samples)),
               "--T_max", str(args.validation_iterations)]
    if resume:
        options += ["--resume", resume.as_posix()]
    opts = get_options(options)
    opts.save_dir = str(out)
    config = dict(method="NCS", variant="full", distribution=args.distribution, size=args.size,
                  seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  epoch_size=args.epoch_size, iterations=args.train_iterations,
                  upstream_commit=UPSTREAM["PDP-NCS"][1], hardware=hardware(device))
    config_file = out / "run_config.json"
    if resume:
        previous = json.loads(config_file.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in config.items() if key != "hardware"):
            raise ValueError("Resume must use the original NCS configuration")
        if resume.parent != out or not resume.stem.startswith("epoch-"):
            raise ValueError("Resume a checkpoint from this run directory")
    else:
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    epoch = (int(resume.stem.split("-")[1]) + 1) if resume else 0

    def shared_dataset(filename=None, size=20, num_samples=10000, offset=0, silence=False):
        nonlocal epoch
        if filename is not None or silence:
            xy = synthetic_set(args.distribution, size, num_samples + offset, "validation")[offset:]
        else:
            rng = np.random.default_rng([args.seed, size, epoch + 1])
            xy = generate(rng, num_samples, size, args.distribution)
            epoch += 1
        return [{"coordinates": item} for item in torch.from_numpy(xy)]

    PDP.make_dataset = staticmethod(shared_dataset)
    run(opts)


def evaluate(args, device):
    PPO, get_options, PDP, PDTSP, _ = import_ncs(args.upstream)
    config = json.loads((args.checkpoint.parent / "run_config.json").read_text(encoding="utf-8"))
    if args.checkpoint.name != f"epoch-{config['epochs'] - 1}.pt":
        raise ValueError("Evaluation requires the final NCS checkpoint")
    if args.lilim_archive or args.size != config["size"]:
        raise ValueError("Use the size-matched NCS checkpoint for synthetic evaluation")
    options = ["--problem", "pdtsp", "--graph_size", str(config["size"]),
               "--eval_only", "--no_DDP", "--no_tb", "--no_progress_bar", "--no_saving",
               "--shared_critic", "--val_m", "1", "--batch_size", str(config["batch_size"]),
               "--epoch_size", str(config["epoch_size"]),
               "--inference_sample_size", str(args.initial_samples),
               "--inference_sample_batch", str(args.sample_chunk), "--T_max", str(max(args.budgets))]
    if device.type == "cpu":
        options.append("--no_cuda")
    opts = get_options(options)
    opts.device = device
    problem = PDTSP(size=config["size"], init_val_method=opts.init_val_method, check_feasible=False)
    agent = PPO(problem.name, problem.size, opts)
    agent.load(str(args.checkpoint))
    agent.eval()
    with args.checkpoint.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()
    native_step = problem.step
    budgets = set(args.budgets)

    def decoder(coords):
        incumbent = None
        completed = 0
        routes = {}

        def track(batch, solution, action, objective, history, zoom=False):
            nonlocal incumbent, completed
            if incumbent is None:
                incumbent = solution.clone()
            result = native_step(batch, solution, action, objective, history,
                                 best_sol=incumbent, zoom=zoom)
            completed += 1
            if completed in budgets:
                routes[completed] = incumbent.clone()
            return result

        problem.step = track
        try:
            _, _, best_history, _ = agent.rollout(problem, 1, {"coordinates": coords}, False)
        finally:
            problem.step = native_step
        out = {}
        for budget, successors in routes.items():
            visits = PDP.direct_solution(successors)
            closed = torch.cat((visits, visits[:, :1]), dim=1)
            out[budget] = best_history[:, budget], closed
        if out.keys() != budgets or completed != max(budgets):
            raise RuntimeError("NCS did not return all requested search budgets")
        return out

    run_evaluation(args, device, config, decoder, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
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
    training.add_argument("--validation-samples", type=int, default=16)
    training.add_argument("--validation-iterations", type=int, default=250)
    training.add_argument("--checkpoint-interval", type=int, default=10)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--resume", type=Path)
    evaluation = sub.add_parser("evaluate")
    evaluation_arguments(evaluation)
    evaluation.set_defaults(budgets=[1000, 2000, 3000])
    evaluation.add_argument("--initial-samples", type=int, default=128)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.size < 4 or args.size % 2:
        parser.error("Use positive batch size and threads and an even customer count")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.action == "train":
        if (device.type != "cuda" or args.epochs < 1 or args.epoch_size < args.batch_size
                or args.epoch_size % args.batch_size or args.train_iterations < 1
                or args.validation_iterations < 1 or args.validation_samples < 1
                or args.checkpoint_interval < 1 or args.seed < 0):
            parser.error("NCS training needs one CUDA device and a valid, divisible training budget")
        train_with_resources(train, args, device, args.out)
    else:
        if min(args.budgets) < 1 or args.initial_samples < 1 or args.sample_chunk < 1:
            parser.error("Use positive search iterations, initial samples and sample chunk")
        evaluate(args, device)


if __name__ == "__main__":
    main()
