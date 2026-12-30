# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Validate run-ci on GitHub-hosted runners. Never import code from a PR."""

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

LABEL = "run-ci"
LEGACY = ("common_env.sh", "run_qwen3_4b.sh", "start_ray.sh", "stop_ray.sh")
QUEUE_VERSIONS = {"0.1.2", "0.1.5"}


def api(path, data=None):
    command = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if data is None:
        return json.loads(subprocess.check_output(command))
    subprocess.run(
        command + ["--method", "POST", "--input", "-"], input=json.dumps(data), text=True, check=True
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print(f"{name}={value}", file=stream)


def check_writer(login):
    access = api(f"collaborators/{quote(login, safe='')}/permission")
    require(access["permission"] in {"admin", "maintain", "write"}, "Adding run-ci requires write access.")


def verify(number, base, head, merge=None):
    """Pin the label event to the live PR and both parents of its test merge."""
    require(re.fullmatch(r"[1-9][0-9]*", number), "Invalid PR number.")
    revisions = (base, head) if merge is None else (base, head, merge)
    for sha in revisions:
        require(re.fullmatch(r"[0-9a-f]{40}", sha), "Expected a full commit SHA.")

    for attempt in range(5):
        pr = api(f"pulls/{number}")
        require(
            pr["state"] == "open" and pr["draft"] is False and pr["head"]["repo"],
            "Expected an open, non-draft PR with a live source repository.",
        )
        require(any(label["name"] == LABEL for label in pr["labels"]), "run-ci was removed.")
        require(
            (pr["base"]["sha"], pr["head"]["sha"]) == (base, head),
            "PR changed. Review the new revision and reapply run-ci.",
        )
        require(pr["mergeable"] is not False, "Resolve merge conflicts before running HCU CI.")
        if pr["mergeable"] and pr["merge_commit_sha"]:
            break
        if attempt < 4:
            time.sleep(3)
    else:
        raise ValueError("GitHub has not prepared a test merge. Reapply run-ci later.")

    current = api(f"git/ref/pull/{number}/merge")["object"]["sha"]
    require(
        current == pr["merge_commit_sha"] and (merge is None or current == merge),
        "The PR merge ref changed. Review the revision and reapply run-ci.",
    )
    parents = api(f"git/commits/{current}")["parents"]
    require([p["sha"] for p in parents] == [base, head], "Unexpected merge parents.")
    return current, pr["head"]["repo"]["full_name"] == os.environ["GITHUB_REPOSITORY"]


def dispatch(event):
    pr = event["pull_request"]
    if event["action"] != "labeled" or event["label"]["name"] != LABEL or pr["draft"]:
        return
    for login in {event["sender"]["login"], os.environ["GITHUB_TRIGGERING_ACTOR"]}:
        check_writer(login)
    number = str(pr["number"])
    base, head = pr["base"]["sha"], pr["head"]["sha"]
    merge, _ = verify(number, base, head, pr["merge_commit_sha"])
    api(
        "actions/workflows/hcu-pr-tests.yml/dispatches",
        {
            "ref": event["repository"]["default_branch"],
            "inputs": {"pr": number, "base_sha": base, "head_sha": head, "merge_sha": merge},
        },
    )
    print(f"Requested HCU tests for PR #{number} at {merge}.")


def validate(inputs):
    require(inputs.get("merge_sha"), "The dispatch must pin a merge SHA.")
    merge, same_repo = verify(inputs["pr"], inputs["base_sha"], inputs["head_sha"], inputs["merge_sha"])
    output("head_sha", inputs["head_sha"])
    output("merge_sha", merge)
    output("same_repo", str(same_repo).lower())


def profile(tree, same_repo):
    require(not tree["truncated"], "Cannot classify a truncated base tree.")
    entries = {item["path"]: item["type"] for item in tree["tree"]}
    native = entries.get("hcu_example/run_hcu_ci.sh") == "blob"
    modular = entries.get("examples/run_hcu_ci.sh") == "blob"
    require(not (native and modular), "Ambiguous HCU launchers on the base branch.")
    if modular:
        require(
            entries.get("tools/prepare_slime.py") == "blob" and entries.get("3rdparty/slime") == "commit",
            "Missing the Slime submodule or HCU preparation tool.",
        )
        return "submodule"
    if native:
        return "native"
    if all(entries.get(f"hcu_example/{file}") == "blob" for file in LEGACY):
        require(same_repo, "Fork PRs cannot run on the legacy BW1000 runner.")
        return "legacy"
    raise ValueError("No supported HCU launcher on the base branch.")


def queue_version(merge):
    # Read data only. All package names, versions and wheel hashes are pinned on main.
    blob = api(f"contents/requirements.txt?ref={merge}")
    require(blob["type"] == "file" and blob["encoding"] == "base64", "Invalid requirements.")
    lines = base64.b64decode(blob["content"]).decode("utf-8").splitlines()
    specs = [line.strip() for line in lines if re.match(r"^\s*straw[-_]queue\b", line, re.IGNORECASE)]
    require(len(specs) == 1, "Expected one straw-queue requirement.")
    match = re.fullmatch(r"straw-queue\s*(?:>=|==)\s*([0-9.]+)", specs[0])
    require(match and match[1] in QUEUE_VERSIONS, "Unreviewed straw-queue version.")
    return match[1]


def prepare(inputs):
    tree = api(f"git/trees/{inputs['base_sha']}?recursive=1")
    layout = profile(tree, os.environ["SAME_REPO"] == "true")
    print(f"Base layout: {layout}")
    if layout == "legacy":
        require(os.environ["LEGACY_CONFIGURED"] == "true", "Missing BW1000 repository variables.")
    else:
        require(os.environ["ARC_CONFIGURED"] == "true", "Set HCU_BASE_IMAGE and CI_MODEL_PATH.")
    if layout == "submodule":
        output("queue", queue_version(inputs["merge_sha"]))
    output("profile", layout)


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    command = sys.argv[1]
    if command == "dispatch":
        dispatch(event)
    else:
        require(
            os.environ["GITHUB_REF"] == "refs/heads/" + event["repository"]["default_branch"],
            "Dispatch HCU PR tests only from the default branch.",
        )
        {"validate": validate, "prepare": prepare}[command](event["inputs"])


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
