"""
Rebuilds the command that produced a run from its args.yaml, and runs it.

    python jobs/rerun.py experiments/drift/v22_cov4.0_gap2.0_s0
    python jobs/rerun.py --run experiments/drift/v18_pre_s0 experiments/drift/v22_cov4.0_gap2.0_s0
    python jobs/rerun.py --root rerun --run experiments/strait/v21_probe_gap2.0_s*

Without --run the commands are only printed. Each run is written to
<root>/<group>/<name> (default root: rerun), so the shipped records under
experiments/ are never overwritten. A checkpoint path that points at another
run, such as --resume_pretrained, is redirected to the same root, so that run
must be rerun first: v18_pre_s* before every 2D EXPANSE run, and the run named
in --resume_pretrained before an fh_* run. Arguments the current parser does
not accept are dropped and reported.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SKIP = {"dir", "problem_setup", "uncertainty_estimator"}


def module_of(args):
    if "problem_setup" in args:
        return "adm.task_agnostic"
    if "expand_nfe" in args:
        return "expanse.run_qm9_flow"
    return "expanse.run"


def parser_of(module):
    if module == "adm.task_agnostic":
        from adm.explore import build_parser
        from adm.task_agnostic import add_extra_args
        return build_parser(add_extra_args)
    if module == "expanse.run_qm9_flow":
        from expanse.run_qm9_flow import build_parser
        return build_parser()
    from expanse.run import build_parser
    return build_parser()


def redirect(value, out_root):
    v = str(value)
    if "/checkpoints/" not in v:
        return v
    i = v.find("experiments/")
    if i < 0:
        return v
    return str(out_root / v[i + len("experiments/"):])


def command(run_dir, out_root):
    args = yaml.safe_load(open(run_dir / "args.yaml"))
    module = module_of(args)
    target = out_root / run_dir.parent.name / run_dir.name

    pairs = []
    for k, v in args.items():
        if k in SKIP or v is None:
            continue
        if isinstance(v, bool):
            if k == "visualize":
                if not v:
                    pairs.append((k, ["--no_visualize"]))
            elif v:
                pairs.append((k, [f"--{k}"]))
            continue
        pairs.append((k, [f"--{k}", redirect(v, out_root)]))

    head = []
    if module == "adm.task_agnostic":
        head = [str(args["problem_setup"]), str(args["uncertainty_estimator"])]
    head += ["--dir", str(target)]

    tokens = head + [t for _, ts in pairs for t in ts]
    _, unknown = parser_of(module).parse_known_args(tokens)
    bad = {t.lstrip("-") for t in unknown if t.startswith("--")}
    if bad:
        print(f"# {run_dir.name}: dropped arguments the parser does not accept: "
              f"{sorted(bad)}", file=sys.stderr)
    tokens = head + [t for k, ts in pairs if k not in bad and ts[0].lstrip("-") not in bad
                     for t in ts]
    return module, target, tokens


def main():
    p = argparse.ArgumentParser(prog="python jobs/rerun.py")
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--root", type=Path, default=ROOT / "rerun")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()

    out_root = a.root.resolve()
    for d in a.dirs:
        d = d.resolve()
        if not (d / "args.yaml").exists():
            print(f"# {d}: no args.yaml, skipped", file=sys.stderr)
            continue
        module, target, tokens = command(d, out_root)
        cmd = [sys.executable, "-m", module] + tokens
        print(shlex.join(cmd), flush=True)
        if not a.run:
            continue
        if (target / "done").exists():
            print(f"# {target.name}: done, skipped", flush=True)
            continue
        code = subprocess.run(cmd, cwd=ROOT).returncode
        if code != 0:
            sys.exit(f"{target.name} failed with code {code}")
        (target / "done").write_text("ok\n")


if __name__ == "__main__":
    main()
