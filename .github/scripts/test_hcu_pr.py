# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import base64
import os
import unittest
from copy import deepcopy
from unittest.mock import call, patch

import hcu_pr as ci

BASE, HEAD, MERGE = ("a" * 40, "b" * 40, "c" * 40)
INPUTS = {"pr": "25", "base_sha": BASE, "head_sha": HEAD, "merge_sha": MERGE}
NATIVE = "hcu_example/run_hcu_ci.sh"
MODULAR = ("examples/run_hcu_ci.sh", "tools/prepare_slime.py", "3rdparty/slime")
LEGACY = tuple(f"hcu_example/{name}" for name in ci.LEGACY)


def tree(*paths):
    return {
        "truncated": False,
        "tree": [{"path": path, "type": "commit" if path == "3rdparty/slime" else "blob"} for path in paths],
    }


def requirements(text):
    return {"type": "file", "encoding": "base64", "content": base64.b64encode(text.encode()).decode()}


class RoutingTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            os.environ,
            GITHUB_REPOSITORY="owner/repo",
            GITHUB_TRIGGERING_ACTOR="reviewer",
            SAME_REPO="false",
            ARC_CONFIGURED="true",
            LEGACY_CONFIGURED="true",
        )
        env.start()
        self.addCleanup(env.stop)
        self.pr = {
            "number": 25,
            "state": "open",
            "draft": False,
            "labels": [{"name": "run-ci"}],
            "base": {"ref": "releases/new/version", "sha": BASE},
            "head": {"sha": HEAD, "repo": {"full_name": "contributor/repo"}},
            "mergeable": True,
            "merge_commit_sha": MERGE,
        }
        self.event = {
            "action": "labeled",
            "label": {"name": "run-ci"},
            "sender": {"login": "reviewer"},
            "repository": {"default_branch": "trunk"},
            "pull_request": deepcopy(self.pr),
        }
        self.responses = {
            "collaborators/reviewer/permission": {"permission": "write"},
            "pulls/25": self.pr,
            "git/ref/pull/25/merge": {"object": {"sha": MERGE}},
            f"git/commits/{MERGE}": {"parents": [{"sha": BASE}, {"sha": HEAD}]},
            f"git/trees/{BASE}?recursive=1": tree(*MODULAR),
            f"contents/requirements.txt?ref={MERGE}": requirements("straw-queue>=0.1.5"),
        }
        self.posts = []

        def api(path, data=None):
            if data is None:
                return self.responses[path]
            self.posts.append((path, data))

        mock = patch.object(ci, "api", side_effect=api)
        self.api = mock.start()
        self.addCleanup(mock.stop)

    def test_future_branch_dispatches_only_to_default(self):
        ci.dispatch(self.event)
        self.assertEqual(
            self.posts,
            [("actions/workflows/hcu-pr-tests.yml/dispatches", {"ref": "trunk", "inputs": INPUTS})],
        )

    def test_ignore_unrelated_events_and_drafts(self):
        for key, value in [
            ("action", "synchronize"),
            ("label", {"name": "docs"}),
            ("pull_request", {"draft": True}),
        ]:
            ci.dispatch({**self.event, key: value})
        self.api.assert_not_called()

    def test_check_reviewer_and_rerun_actor(self):
        self.responses["collaborators/reader/permission"] = {"permission": "read"}
        for sender, actor in [("reader", "reviewer"), ("reviewer", "reader")]:
            os.environ["GITHUB_TRIGGERING_ACTOR"] = actor
            self.event["sender"]["login"] = sender
            with self.assertRaisesRegex(ValueError, "write access"):
                ci.dispatch(self.event)
        self.assertFalse(self.posts)

    def test_recheck_live_pr_on_both_sides_of_dispatch(self):
        for key, value in [
            ("state", "closed"),
            ("draft", True),
            ("labels", []),
            ("base", {"sha": HEAD}),
            ("head", {**self.pr["head"], "sha": BASE}),
            ("mergeable", False),
            ("merge_commit_sha", HEAD),
        ]:
            with self.subTest(key=key), patch.dict(self.pr, {key: value}):
                with self.assertRaises(ValueError):
                    ci.dispatch(self.event)
                with self.assertRaises(ValueError):
                    ci.validate(INPUTS)
        self.assertFalse(self.posts)

    @patch("hcu_pr.time.sleep")
    def test_github_computing_merge(self, sleep):
        self.pr["mergeable"] = None
        self.event["pull_request"]["merge_commit_sha"] = None
        sleep.side_effect = lambda _: self.pr.update(mergeable=True)
        ci.dispatch(self.event)
        self.assertEqual(self.posts[0][1]["inputs"], INPUTS)

    def test_reject_unrelated_merge_or_swapped_parents(self):
        self.responses[f"git/commits/{MERGE}"]["parents"].reverse()
        with self.assertRaisesRegex(ValueError, "parents"):
            ci.validate(INPUTS)
        self.responses["git/ref/pull/25/merge"]["object"]["sha"] = HEAD
        with self.assertRaisesRegex(ValueError, "merge ref"):
            ci.validate(INPUTS)

    def test_reject_untrusted_dispatch_arguments(self):
        for key, value in [
            ("pr", "25/../26"),
            ("base_sha", "main"),
            ("head_sha", HEAD + "\nkey=data"),
            ("merge_sha", ""),
            ("merge_sha", "refs/pull/25/merge"),
        ]:
            with self.assertRaises(ValueError):
                ci.validate({**INPUTS, key: value})
        self.api.assert_not_called()

    @patch("hcu_pr.output")
    def test_validate_fork_outputs_immutable_revision(self, output):
        ci.validate(INPUTS)
        self.assertEqual(
            output.call_args_list,
            [call("head_sha", HEAD), call("merge_sha", MERGE), call("same_repo", "false")],
        )

    def test_supported_layouts_and_legacy_fork_policy(self):
        self.assertEqual(ci.profile(tree(NATIVE, *LEGACY), False), "native")
        self.assertEqual(ci.profile(tree(*MODULAR), False), "submodule")
        self.assertEqual(ci.profile(tree(*LEGACY), True), "legacy")
        with self.assertRaisesRegex(ValueError, "Fork"):
            ci.profile(tree(*LEGACY), False)

    def test_reject_incomplete_or_ambiguous_layouts(self):
        for bad in [tree(), tree(*MODULAR[:-1]), tree(NATIVE, *MODULAR), {**tree(NATIVE), "truncated": True}]:
            with self.assertRaises(ValueError):
                ci.profile(bad, True)

    @patch("hcu_pr.output")
    def test_base_selects_profile_and_merged_requirement_selects_approved_pin(self, output):
        for version in ("0.1.2", "0.1.5"):
            self.responses[f"contents/requirements.txt?ref={MERGE}"] = requirements(f"straw-queue>={version}")
            ci.prepare(INPUTS)
            self.assertEqual(output.call_args_list, [call("queue", version), call("profile", "submodule")])
            output.reset_mock()

    def test_reject_new_or_injected_requirement(self):
        for spec in [
            "",
            "straw-queue>=9.9",
            "straw-queue==0.1.2\nstraw-queue==0.1.5",
            "straw-queue>=0.1.5 --extra-index-url example.invalid",
        ]:
            self.responses[f"contents/requirements.txt?ref={MERGE}"] = requirements(spec)
            with self.assertRaises(ValueError):
                ci.prepare(INPUTS)

    @patch("hcu_pr.output")
    def test_missing_settings_emit_no_runner_plan(self, output):
        os.environ.update(ARC_CONFIGURED="false", LEGACY_CONFIGURED="false", SAME_REPO="true")
        for layout in [tree(NATIVE), tree(*MODULAR), tree(*LEGACY)]:
            self.responses[f"git/trees/{BASE}?recursive=1"] = layout
            with self.assertRaises(ValueError):
                ci.prepare(INPUTS)
        output.assert_not_called()
