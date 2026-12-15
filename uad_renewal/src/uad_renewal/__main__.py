"""Run one workload over consecutive seeds, emitting JSON Lines."""
import argparse
from dataclasses import asdict
import json

from .evaluation import evaluate
from .simulations import FORMS, MODES, mixture, population, service


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--runs", type=positive, default=1)
    common.add_argument("--n", type=positive, default=None, help="executions per trace")
    commands = parser.add_subparsers(dest="workload", required=True)
    task = commands.add_parser("service", parents=[common])
    task.add_argument("--jobs", type=positive, default=1)
    task.add_argument("--form", choices=FORMS, default="base")
    task.add_argument("--sharing", choices=("private", "mask", "both"), default="private")
    task.add_argument("--control", choices=("live", "prior", "random"), default="live")
    task.add_argument("--select", type=float, default=.85)
    task.add_argument("--reuse", type=float, default=1.)
    task.add_argument("--overlap", type=float, default=0.)
    mix = commands.add_parser("mixture", parents=[common])
    mix.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    mix.add_argument("--shared", action="store_true")
    pop = commands.add_parser("population", parents=[common])
    for option in ("coupled", "perfect", "twin", "routine", "late", "pruned"):
        pop.add_argument("--"+option, action="store_true")
    params = vars(parser.parse_args())
    seed, runs = params.pop("seed"), params.pop("runs")
    name = params.pop("workload")
    if params["n"] is None:
        params["n"] = 2048 if name == "population" else 1024
    simulate = {"service": service, "mixture": mixture, "population": population}[name]
    for i in range(seed, seed+runs):
        try:
            example = simulate(seed=i, **params)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(dict(workload=name, seed=i, parameters=params,
                              **asdict(evaluate(example)))))


if __name__ == "__main__":
    main()
