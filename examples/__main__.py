import argparse
import json
from . import scenarios

WORKFLOWS = {
    "compress": scenarios.compress,
    "tails": scenarios.tails,
    "matvec": scenarios.matvec,
    "batch": scenarios.batch,
    "transpose": scenarios.transpose,
    "bias": scenarios.bias,
    "planning": scenarios.planning,
    "reject": scenarios.reject,
    "artifact": scenarios.artifact,
    "network": scenarios.network,
    "deploy_plan": scenarios.deploy_plan,
    "deploy_artifacts": scenarios.deploy_artifacts,
    "distributed": scenarios.distributed,
}


def main():
    parser = argparse.ArgumentParser(description="Run a production API example")
    parser.add_argument("workflow", nargs="?", choices=WORKFLOWS)
    name = parser.parse_args().workflow
    if name is None:
        result = {key: example() for key, example in WORKFLOWS.items()}
    else:
        result = WORKFLOWS[name]()
    print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
