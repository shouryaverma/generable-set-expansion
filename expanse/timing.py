import sys
import time
from pathlib import Path

import torch
import yaml

from expanse.evaluate import run_kind
from expanse.core import build_domain
from expanse.core import DriftGenerator


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def time_drift(exp_dir: Path, args: dict, n: int, reps: int, ckpt: str, weights: str,
               alpha: float):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = DriftGenerator(
        noise_dim=args["noise_dim"], out_dim=build_domain(args, dev).dim,
        hidden=args["hidden"], depth=args["depth"], steps=args.get("gen_steps", 1),
    ).to(dev)
    blob = torch.load(exp_dir / "checkpoints" / ckpt, map_location=dev)
    gen.load_state_dict(blob[weights] if weights in blob else blob["model"])
    gen.eval()

    # Grad is disabled around the timed region only. ToyProblemSetup trains its base
    # model in __init__, and a no_grad decorator on the whole function kills that; the
    # measurement itself still has to run without autograd so the two samplers are
    # compared under the same conditions.
    with torch.no_grad():
        gen.sample(4096, alpha=alpha, device=dev)
        _sync(dev)

        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            gen.sample(n, alpha=alpha, device=dev)
            _sync(dev)
            ts.append(time.perf_counter() - t0)
    return ts, int(args.get("gen_steps", 1)), _params(gen)


def time_actflow(exp_dir: Path, args: dict, n: int, reps: int, ckpt: str, chunk: int):
    from diffusiongym import construct_env
    from diffusiongym.rewards import DummyReward

    from adm.setups.toy import ToyProblemSetup

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup = ToyProblemSetup(args, device=dev)
    setup.base_model.load_state_dict(
        torch.load(exp_dir / "checkpoints" / ckpt, map_location=dev)
    )
    env = construct_env(setup.base_model, DummyReward(), args["num_steps"])

    with torch.no_grad():
        env.sample(min(chunk, 4096), pbar=False)
        _sync(dev)

        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            left = n
            while left > 0:
                b = min(chunk, left)
                env.sample(b, pbar=False)
                left -= b
            _sync(dev)
            ts.append(time.perf_counter() - t0)
    return ts, int(args["num_steps"]), _params(setup.base_model)


def main():

    n, reps, chunk, ckpt, weights, alpha, dirs = 50_000, 5, 8192, None, "ema", 1.0, []
    for arg in sys.argv[1:]:
        if arg.startswith("--n="):
            n = int(arg.split("=")[1])
        elif arg.startswith("--reps="):
            reps = int(arg.split("=")[1])
        elif arg.startswith("--chunk="):
            chunk = int(arg.split("=")[1])
        elif arg.startswith("--ckpt="):
            ckpt = arg.split("=")[1]
        elif arg.startswith("--weights="):
            weights = arg.split("=")[1]
        elif arg.startswith("--alpha="):
            alpha = float(arg.split("=")[1])
        else:
            dirs.append(arg)

    print(f"{'run':30s}  {'kind':8s}  {'nfe':>4s}  {'params':>9s}  {'median_s':>9s}  "
          f"{'samples_per_s':>14s}  {'ms_per_1k':>10s}")
    for d in dirs:
        d = Path(d)
        try:
            args = yaml.safe_load(open(d / "args.yaml"))
            kind = run_kind(args)
            c = ckpt or "last.pt"
            if kind == "drift":
                ts, nfe, npar = time_drift(d, args, n, reps, c, weights, alpha)
            else:
                ts, nfe, npar = time_actflow(d, args, n, reps, c, chunk)
            ts = sorted(ts)
            med = ts[len(ts) // 2]
            print(f"{d.name:30s}  {kind:8s}  {nfe:4d}  {npar:9,d}  {med:9.4f}  "
                  f"{n / med:14.1f}  {1000.0 * med / (n / 1000.0):10.4f}")
        except Exception as e:
            print(f"{d.name:30s}  FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
