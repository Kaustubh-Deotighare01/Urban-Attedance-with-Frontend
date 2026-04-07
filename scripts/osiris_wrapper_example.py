import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Example contract for wiring this app to a local OSIRIS matcher."
    )
    parser.add_argument("--enroll", required=True, help="Path to enrolled iris image")
    parser.add_argument("--probe", required=True, help="Path to probe iris image")
    args = parser.parse_args()

    enroll_path = Path(args.enroll)
    probe_path = Path(args.probe)

    if not enroll_path.exists() or not probe_path.exists():
        raise SystemExit("Enroll or probe iris image was not found.")

    # Replace this stub with your actual OSIRIS invocation.
    # The Flask app expects JSON on stdout with either:
    #   {"distance": 0.21}
    # or
    #   {"match": true, "score": 0.88}
    #
    # Example shape for a real wrapper:
    # 1. copy enroll/probe files into your OSIRIS input folders
    # 2. run OSIRIS CLI or Docker command
    # 3. read the resulting score file
    # 4. print normalized JSON to stdout

    print(json.dumps({"match": False, "score": 0.0}))


if __name__ == "__main__":
    main()
