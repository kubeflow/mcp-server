# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp import Client, FastMCP

from kubeflow_mcp.common.types import ToolPermission
from kubeflow_mcp.core.authz import (
    AuthzError,
    CallerIdentity,
    Check,
    InvalidArguments,
    ReviewsRateLimited,
    SarAuthorizationMiddleware,
    SubjectAccessReviewer,
    _controller_namespace,
    describe,
    identity_from_claims,
    required_checks,
)
from kubeflow_mcp.core.config import AuthzConfig
from kubeflow_mcp.core.resilience import RateLimiter

DELETE_JOB = ToolPermission("delete", "trainer.kubeflow.org", "trainjobs")
GET_JOB = ToolPermission("get", "trainer.kubeflow.org", "trainjobs")
CREATE_POD = ToolPermission("create", "", "pods", when="include_packages")
POD_LOG = ToolPermission("get", "", "pods/log")
LIST_NODES = ToolPermission("list", "", "nodes", cluster_wide=True)
ALICE = CallerIdentity("alice", ("team-a",))


class FakeAuthorizationApi:
    """Answers SubjectAccessReviews from a set of allowed (user, verb, resource, namespace).

    An entry with a fifth item, the object name, acts like a rule with resourceNames: it
    allows only a request that names that object.
    """

    def __init__(self, allowed=(), error: Exception | None = None):
        self.allowed = set(allowed)
        self.error = error
        self.reviews: list[Any] = []

    def create_subject_access_review(self, review, **kwargs):
        self.reviews.append(review)
        if self.error is not None:
            raise self.error
        attrs = review.spec.resource_attributes
        resource = attrs.resource + (f"/{attrs.subresource}" if attrs.subresource else "")
        key = (review.spec.user, attrs.verb, resource, attrs.namespace)
        allowed = key in self.allowed or (*key, attrs.name) in self.allowed
        return SimpleNamespace(status=SimpleNamespace(allowed=allowed, denied=False))


def _default_namespace(namespace):
    return namespace or "default"


class TestIdentity:
    def test_user_and_groups_from_claims_with_prefixes(self):
        config = AuthzConfig(mode="sar", username_prefix="oidc:", groups_prefix="oidc:")
        identity = identity_from_claims({"sub": "alice", "groups": ["team-a", 7, ""]}, config)
        assert identity == CallerIdentity("oidc:alice", ("oidc:team-a", "system:authenticated"))

    @pytest.mark.parametrize("groups", [7, {"team-a": True}, 3.5])
    def test_malformed_groups_claim_gives_no_identity(self, groups):
        assert identity_from_claims({"sub": "alice", "groups": groups}, AuthzConfig()) is None

    def test_reserved_groups_are_dropped(self):
        claims = {"sub": "mallory", "groups": ["system:masters", "team-a"]}
        identity = identity_from_claims(claims, AuthzConfig(mode="sar"))
        assert identity.groups == ("team-a", "system:authenticated")

    def test_a_prefix_keeps_claims_out_of_reserved_names(self):
        config = AuthzConfig(mode="sar", username_prefix="oidc:", groups_prefix="oidc:")
        identity = identity_from_claims(
            {"sub": "system:admin", "groups": ["system:masters"]}, config
        )
        assert identity == CallerIdentity(
            "oidc:system:admin", ("oidc:system:masters", "system:authenticated")
        )

    def test_custom_claims_and_single_group_string(self):
        config = AuthzConfig(mode="sar", user_claim="email", groups_claim="roles")
        identity = identity_from_claims({"email": "a@example.com", "roles": "admins"}, config)
        assert identity == CallerIdentity("a@example.com", ("admins", "system:authenticated"))

    @pytest.mark.parametrize(
        "claims",
        [
            {},
            {"sub": ""},
            {"sub": 42},
            {"auth_method": "api_key"},
            {"sub": "system:admin"},
            {"sub": "system:serviceaccount:kube-system:replicaset-controller"},
        ],
    )
    def test_no_usable_user_claim(self, claims):
        assert identity_from_claims(claims, AuthzConfig(mode="sar")) is None


class TestRequiredChecks:
    def test_namespace_from_argument(self):
        checks = required_checks((DELETE_JOB,), {"namespace": "team-a"}, _default_namespace)
        assert checks == [Check(DELETE_JOB, "team-a")]

    def test_default_namespace_when_omitted(self):
        assert required_checks((DELETE_JOB,), {}, _default_namespace) == [
            Check(DELETE_JOB, "default")
        ]

    def test_named_permission_carries_the_object_name(self):
        named = GET_JOB._replace(name="name")
        checks = required_checks((named, POD_LOG), {"name": "job-a"}, _default_namespace)
        assert checks == [Check(named, "default", "job-a"), Check(POD_LOG, "default")]

    @pytest.mark.parametrize("value", [None, "", 7, ["job-a"]])
    def test_name_that_is_not_a_name_is_left_out(self, value):
        named = GET_JOB._replace(name="name")
        checks = required_checks((named,), {"name": value}, _default_namespace)
        assert checks == [Check(named, "default")]

    def test_when_skips_until_the_argument_is_set(self):
        perms = (GET_JOB, CREATE_POD)
        assert required_checks(perms, {}, _default_namespace) == [Check(GET_JOB, "default")]
        assert required_checks(perms, {"include_packages": True}, _default_namespace) == [
            Check(GET_JOB, "default"),
            Check(CREATE_POD, "default"),
        ]

    def test_cluster_wide_has_no_namespace_and_needs_no_resolver(self):
        def unresolvable(namespace):
            raise AssertionError("not needed")

        assert required_checks((LIST_NODES,), {}, unresolvable) == [Check(LIST_NODES, None)]

    @pytest.mark.parametrize(
        ("value", "needed"),
        [(True, True), ("true", True), (1, True), (False, False), ("false", False), (0, False)],
    )
    def test_boolean_when_is_read_like_the_tool_reads_it(self, value, needed):
        checks = required_checks(
            (GET_JOB, CREATE_POD),
            {"include_packages": value},
            _default_namespace,
            {"include_packages"},
        )
        assert (Check(CREATE_POD, "default") in checks) is needed

    def test_unparseable_boolean_is_refused(self):
        with pytest.raises(InvalidArguments):
            required_checks(
                (CREATE_POD,),
                {"include_packages": "maybe"},
                _default_namespace,
                {"include_packages"},
            )

    def test_unless_skips_when_the_argument_is_given(self):
        list_crds = ToolPermission(
            "list", "apiextensions.k8s.io", "customresourcedefinitions", True, unless="name"
        )
        get_crd = ToolPermission(
            "get", "apiextensions.k8s.io", "customresourcedefinitions", True, when="name"
        )
        perms = (list_crds, get_crd)
        assert required_checks(perms, {}, _default_namespace) == [Check(list_crds, None)]
        # Any name, even empty, takes the tool's single-CRD path.
        for name in ("trainjobs.trainer.kubeflow.org", ""):
            assert required_checks(perms, {"name": name}, _default_namespace) == [
                Check(get_crd, None)
            ]

    def test_resolver_without_a_namespace_checks_cluster_wide(self):
        assert required_checks((POD_LOG,), {}, lambda namespace: None) == [Check(POD_LOG, None)]

    def test_controller_namespace_follows_the_tool(self, monkeypatch):
        monkeypatch.setattr(
            "kubeflow_mcp.trainer.api.platform._get_controller_namespace", lambda: None
        )
        assert _controller_namespace(None) is None
        assert _controller_namespace("kubeflow-system") == "kubeflow-system"
        monkeypatch.setattr(
            "kubeflow_mcp.trainer.api.platform._get_controller_namespace", lambda: "trainer"
        )
        assert _controller_namespace(None) == "trainer"

    @pytest.mark.parametrize("namespace", ["Team_A", "../kube-system", "a" * 64, ""])
    def test_invalid_namespace_is_refused_before_any_review(self, namespace):
        with pytest.raises(InvalidArguments):
            required_checks((GET_JOB,), {"namespace": namespace}, _default_namespace)

    def test_non_string_namespace_is_refused(self):
        with pytest.raises(InvalidArguments):
            required_checks((GET_JOB,), {"namespace": ["a", "b"]}, _default_namespace)


def test_describe_names_resource_like_kubectl():
    assert describe(DELETE_JOB, "team-a") == (
        "delete trainjobs.trainer.kubeflow.org in namespace 'team-a'"
    )
    assert describe(DELETE_JOB, "team-a", "job-a") == (
        "delete trainjobs.trainer.kubeflow.org 'job-a' in namespace 'team-a'"
    )
    assert describe(POD_LOG, "ns") == "get pods/log in namespace 'ns'"
    assert describe(LIST_NODES, None) == "list nodes cluster-wide"


class TestReviewer:
    def test_sends_caller_and_resource_attributes(self):
        api = FakeAuthorizationApi(allowed={("alice", "get", "pods/log", "team-a")})
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=0)
        assert reviewer.missing(ALICE, [Check(POD_LOG, "team-a")]) == []
        spec = api.reviews[0].spec
        assert (spec.user, spec.groups) == ("alice", ["team-a"])
        attrs = spec.resource_attributes
        assert (attrs.verb, attrs.group, attrs.resource, attrs.subresource, attrs.namespace) == (
            "get",
            "",
            "pods",
            "log",
            "team-a",
        )

    def test_sends_the_object_name_so_resource_names_rules_match(self):
        # alice may delete job-a only, as with a Role that lists it in resourceNames.
        api = FakeAuthorizationApi(allowed={("alice", "delete", "trainjobs", "team-a", "job-a")})
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=30)
        assert reviewer.missing(ALICE, [Check(DELETE_JOB, "team-a", "job-a")]) == []
        assert api.reviews[0].spec.resource_attributes.name == "job-a"
        # Cached per object: job-a's answer is not reused for job-b.
        assert reviewer.missing(ALICE, [Check(DELETE_JOB, "team-a", "job-b")]) == [
            "delete trainjobs.trainer.kubeflow.org 'job-b' in namespace 'team-a'"
        ]
        assert reviewer.missing(ALICE, [Check(DELETE_JOB, "team-a")]) != []

    def test_lists_every_missing_permission(self):
        api = FakeAuthorizationApi(allowed={("alice", "get", "trainjobs", "team-a")})
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=0)
        checks = [Check(GET_JOB, "team-a"), Check(DELETE_JOB, "team-a"), Check(LIST_NODES, None)]
        assert reviewer.missing(ALICE, checks) == [
            "delete trainjobs.trainer.kubeflow.org in namespace 'team-a'",
            "list nodes cluster-wide",
        ]

    def test_explicit_deny_wins(self):
        class DenyingApi(FakeAuthorizationApi):
            def create_subject_access_review(self, review, **kwargs):
                return SimpleNamespace(status=SimpleNamespace(allowed=True, denied=True))

        reviewer = SubjectAccessReviewer(lambda: DenyingApi(), cache_ttl=0)
        assert reviewer.missing(ALICE, [Check(GET_JOB, "team-a")]) != []

    @pytest.mark.parametrize(
        "api",
        [
            FakeAuthorizationApi(error=RuntimeError("timed out")),
            SimpleNamespace(create_subject_access_review=lambda *a, **k: SimpleNamespace()),
        ],
        ids=["api-error", "no-status"],
    )
    def test_undecided_raises(self, api):
        with pytest.raises(AuthzError):
            SubjectAccessReviewer(lambda: api, cache_ttl=0).missing(ALICE, [Check(GET_JOB, "ns")])

    def test_no_decision_from_a_failed_evaluation_is_not_cached_as_a_denial(self):
        class UndecidedApi(FakeAuthorizationApi):
            def create_subject_access_review(self, review, **kwargs):
                self.reviews.append(review)
                status = SimpleNamespace(allowed=False, denied=False, evaluation_error="down")
                return SimpleNamespace(status=status)

        api = UndecidedApi()
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=30, clock=lambda: 0.0)
        for _ in range(2):
            with pytest.raises(AuthzError):
                reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        assert len(api.reviews) == 2

    def test_a_decision_stands_despite_an_evaluation_error(self):
        class PartlyFailedApi(FakeAuthorizationApi):
            def create_subject_access_review(self, review, **kwargs):
                status = SimpleNamespace(allowed=True, denied=False, evaluation_error="one rule")
                return SimpleNamespace(status=status)

        reviewer = SubjectAccessReviewer(lambda: PartlyFailedApi(), cache_ttl=0)
        assert reviewer.missing(ALICE, [Check(GET_JOB, "ns")]) == []

    @pytest.mark.parametrize("full_cache", [False, True])
    def test_an_older_review_does_not_replace_a_newer_answer(self, full_cache, monkeypatch):
        """A slow allow that started before a revocation must not overwrite the later deny,
        also when storing it finds the cache full and evicts that deny."""
        if full_cache:
            monkeypatch.setattr("kubeflow_mcp.core.authz.MAX_CACHE_ENTRIES", 2)
        now = [0.0]
        reviewer = None
        slow = []

        class RevokedMidwayApi(FakeAuthorizationApi):
            def create_subject_access_review(self, review, **kwargs):
                if not slow and review.spec.resource_attributes.namespace == "ns":
                    slow.append(review)
                    self.reviews.append(review)
                    # While this (allowing) review is in flight, the permission is
                    # revoked and a later call stores the new answer.
                    now[0] = 5.0
                    self.allowed = set()
                    assert reviewer.missing(ALICE, [Check(GET_JOB, "ns")]) != []
                    if full_cache:  # another call fills the cache, which drops that deny
                        reviewer.missing(ALICE, [Check(GET_JOB, "third")])
                        assert len(reviewer._cache) == 1
                    return SimpleNamespace(status=SimpleNamespace(allowed=True, denied=False))
                return super().create_subject_access_review(review, **kwargs)

        api = RevokedMidwayApi(allowed={("alice", "get", "trainjobs", "ns")})
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=30, clock=lambda: now[0])
        if full_cache:
            reviewer.missing(ALICE, [Check(GET_JOB, "other")])
        reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        now[0] = 6.0
        assert reviewer.missing(ALICE, [Check(GET_JOB, "ns")]) != []
        assert len(api.reviews) == (5 if full_cache else 2)

    def test_cache_reuses_a_decision_until_it_expires(self):
        api = FakeAuthorizationApi(allowed={("alice", "get", "trainjobs", "ns")})
        now = [0.0]
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=30, clock=lambda: now[0])
        reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        now[0] = 29.0
        reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        assert len(api.reviews) == 1
        now[0] = 30.0
        reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        assert len(api.reviews) == 2

    def test_cache_is_per_group_set(self):
        api = FakeAuthorizationApi()
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=30, clock=lambda: 0.0)
        reviewer.missing(CallerIdentity("alice", ("team-a",)), [Check(GET_JOB, "ns")])
        reviewer.missing(CallerIdentity("alice", ("team-b",)), [Check(GET_JOB, "ns")])
        assert len(api.reviews) == 2

    def test_cache_is_per_caller(self):
        api = FakeAuthorizationApi(allowed={("alice", "get", "trainjobs", "ns")})
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=30, clock=lambda: 0.0)
        assert reviewer.missing(ALICE, [Check(GET_JOB, "ns")]) == []
        assert reviewer.missing(CallerIdentity("bob", ()), [Check(GET_JOB, "ns")]) != []

    def test_cache_stays_bounded_whatever_namespaces_callers_send(self, monkeypatch):
        monkeypatch.setattr("kubeflow_mcp.core.authz.MAX_CACHE_ENTRIES", 10)
        now = [0.0]
        reviewer = SubjectAccessReviewer(
            lambda: FakeAuthorizationApi(), cache_ttl=30, clock=lambda: now[0]
        )
        for i in range(10):
            reviewer.missing(ALICE, [Check(GET_JOB, f"old-{i}")])
        now[0] = 100.0  # the cache is full of expired entries: only they go
        reviewer.missing(ALICE, [Check(GET_JOB, "fresh")])
        assert len(reviewer._cache) == 1
        for i in range(25):  # a burst of fresh ones never passes the cap
            reviewer.missing(ALICE, [Check(GET_JOB, f"ns-{i}")])
        assert len(reviewer._cache) <= 10

    def test_limiter_bounds_reviews_sent_but_not_cached_answers(self):
        api = FakeAuthorizationApi(allowed={("alice", "get", "trainjobs", "ns")})
        reviewer = SubjectAccessReviewer(
            lambda: api,
            cache_ttl=30,
            clock=lambda: 0.0,
            limiter=RateLimiter(rate=0.001, capacity=2),
        )
        for _ in range(5):  # one review, then cached answers that cost nothing
            assert reviewer.missing(ALICE, [Check(GET_JOB, "ns")]) == []
        reviewer.missing(ALICE, [Check(GET_JOB, "other")])
        with pytest.raises(ReviewsRateLimited):
            reviewer.missing(ALICE, [Check(GET_JOB, "third")])
        assert len(api.reviews) == 2

    def test_zero_ttl_never_caches(self):
        api = FakeAuthorizationApi()
        reviewer = SubjectAccessReviewer(lambda: api, cache_ttl=0, clock=lambda: 0.0)
        reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        reviewer.missing(ALICE, [Check(GET_JOB, "ns")])
        assert len(api.reviews) == 2


def _server(api, claims, calls, empty=False, limiter=None):
    """A server with one guarded tool, execute_tool and an unguarded meta-tool."""
    mcp = FastMCP("authz-test")

    def delete_training_job(name: str, namespace: str | None = None) -> dict:
        calls.append(("delete_training_job", name, namespace))
        return {"deleted": name}

    def execute_tool(tool_name: str, arguments: dict | None = None) -> dict:
        calls.append(("execute_tool", tool_name))
        return {"ran": tool_name}

    def find_tools(query: str) -> dict:
        calls.append(("find_tools", query))
        return {"tools": []}

    for tool in (delete_training_job, execute_tool, find_tools):
        mcp.tool()(tool)
    mcp.add_middleware(
        SarAuthorizationMiddleware(
            AuthzConfig(mode="sar"),
            {"delete_training_job": (DELETE_JOB,), **({"find_tools": ()} if empty else {})},
            {"delete_training_job": _default_namespace},
            SubjectAccessReviewer(lambda: api, cache_ttl=0, limiter=limiter),
            lambda: claims,
        )
    )
    return mcp


ALLOW_ALICE = {("alice", "delete", "trainjobs", "team-a")}


class TestMiddleware:
    async def test_allowed_call_runs(self):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), {"sub": "alice"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "delete_training_job", {"name": "j", "namespace": "team-a"}
            )
        assert not result.is_error
        assert calls == [("delete_training_job", "j", "team-a")]

    async def test_denied_call_never_runs_and_names_the_permission(self):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), {"sub": "bob"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "delete_training_job", {"name": "j", "namespace": "team-a"}, raise_on_error=False
            )
        assert result.is_error
        body = result.structured_content
        assert body["error_code"] == "PERMISSION_DENIED"
        assert body["details"]["missing_permissions"] == [
            "delete trainjobs.trainer.kubeflow.org in namespace 'team-a'"
        ]
        assert calls == []

    async def test_other_namespace_is_denied(self):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), {"sub": "alice"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "delete_training_job", {"name": "j", "namespace": "team-b"}, raise_on_error=False
            )
        assert result.is_error and calls == []

    async def test_execute_tool_is_checked_as_the_tool_it_runs(self):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), {"sub": "bob"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "execute_tool",
                {
                    "tool_name": "delete_training_job",
                    "arguments": {"name": "j", "namespace": "team-a"},
                },
                raise_on_error=False,
            )
        assert result.is_error and calls == []

    async def test_tool_with_an_empty_declaration_needs_no_identity(self):
        calls = []
        api = FakeAuthorizationApi()
        mcp = _server(api, None, calls, empty=True)
        async with Client(mcp) as client:
            result = await client.call_tool("find_tools", {"query": "jobs"})
        assert not result.is_error and api.reviews == []

    async def test_identity_refusal_is_audited_without_the_claims(self, caplog):
        mcp = _server(FakeAuthorizationApi(), {"sub": "system:admin", "email": "x@y"}, [])
        with caplog.at_level("WARNING", logger="kubeflow_mcp.core.authz"):
            async with Client(mcp) as client:
                await client.call_tool(
                    "delete_training_job", {"name": "j", "namespace": "a"}, raise_on_error=False
                )
        records = [r for r in caplog.records if r.getMessage() == "authz_no_identity"]
        assert len(records) == 1 and records[0].audit is True
        assert "x@y" not in str(records[0].__dict__)

    async def test_tool_without_permissions_passes_through(self):
        calls = []
        api = FakeAuthorizationApi()
        mcp = _server(api, None, calls)
        async with Client(mcp) as client:
            await client.call_tool("find_tools", {"query": "jobs"})
        assert calls == [("find_tools", "jobs")] and api.reviews == []

    @pytest.mark.parametrize("claims", [None, {"auth_method": "api_key"}])
    async def test_no_verified_user_is_refused(self, claims):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), claims, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "delete_training_job", {"name": "j", "namespace": "team-a"}, raise_on_error=False
            )
        assert result.is_error and calls == []
        assert "no usable verified identity" in result.structured_content["error"]

    async def test_review_failure_refuses_the_call(self, caplog):
        calls = []
        error = RuntimeError("HTTP response body: internal detail")
        mcp = _server(FakeAuthorizationApi(error=error), {"sub": "alice"}, calls)
        with caplog.at_level("WARNING", logger="kubeflow_mcp.core.authz"):
            async with Client(mcp) as client:
                result = await client.call_tool(
                    "delete_training_job",
                    {"name": "j", "namespace": "team-a"},
                    raise_on_error=False,
                )
        assert result.is_error and calls == []
        assert result.structured_content["error_code"] == "PERMISSION_DENIED"
        # The API server's response stays in the server log, not in the refusal.
        assert "internal detail" not in str(result.structured_content)
        assert "internal detail" not in result.content[0].text
        records = [r for r in caplog.records if r.getMessage() == "authz_unavailable"]
        assert len(records) == 1 and records[0].audit is True and records[0].user == "alice"

    async def test_too_many_reviews_refuse_the_call_as_rate_limited(self, caplog):
        """New namespaces always miss the cache, so the reviews they cost are limited."""
        calls = []
        api = FakeAuthorizationApi(ALLOW_ALICE)
        limiter = RateLimiter(rate=0.001, capacity=2)
        mcp = _server(api, {"sub": "bob"}, calls, limiter=limiter)
        with caplog.at_level("WARNING", logger="kubeflow_mcp.core.authz"):
            async with Client(mcp) as client:
                codes = [
                    (
                        await client.call_tool(
                            "delete_training_job",
                            {"name": "j", "namespace": f"ns-{i}"},
                            raise_on_error=False,
                        )
                    ).structured_content["error_code"]
                    for i in range(4)
                ]
        assert codes == ["PERMISSION_DENIED", "PERMISSION_DENIED", "RATE_LIMITED", "RATE_LIMITED"]
        assert len(api.reviews) == 2 and calls == []
        records = [r for r in caplog.records if r.getMessage() == "authz_rate_limited"]
        assert len(records) == 2 and records[0].audit is True and records[0].user == "bob"

    async def test_execute_tool_cannot_reach_a_tool_this_server_did_not_register(self):
        """The registry behind execute_tool is process-wide; another server's tool is refused."""
        calls = []
        api = FakeAuthorizationApi(ALLOW_ALICE)
        mcp = _server(api, {"sub": "alice"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "execute_tool",
                {"tool_name": "delete_runtime", "arguments": {"name": "rt", "confirmed": True}},
                raise_on_error=False,
            )
        assert result.is_error and calls == [] and api.reviews == []
        assert result.structured_content["error_code"] == "RESOURCE_NOT_FOUND"

    @pytest.mark.parametrize(
        "arguments",
        [
            {"tool_name": ["delete_training_job"], "arguments": {}},
            {"tool_name": "delete_training_job", "arguments": "name=j"},
        ],
    )
    async def test_malformed_execute_tool_is_refused(self, arguments):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), {"sub": "alice"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool("execute_tool", arguments, raise_on_error=False)
        assert result.is_error and calls == []
        assert result.structured_content["error_code"] == "VALIDATION_ERROR"

    async def test_invalid_namespace_is_a_validation_error_and_sends_no_review(self):
        calls = []
        api = FakeAuthorizationApi(ALLOW_ALICE)
        mcp = _server(api, {"sub": "alice"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "delete_training_job", {"name": "j", "namespace": "Team_A"}, raise_on_error=False
            )
        assert result.structured_content["error_code"] == "VALIDATION_ERROR"
        assert calls == [] and api.reviews == []

    async def test_reserved_user_is_refused(self):
        calls = []
        api = FakeAuthorizationApi({("system:admin", "delete", "trainjobs", "team-a")})
        mcp = _server(api, {"sub": "system:admin"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "delete_training_job", {"name": "j", "namespace": "team-a"}, raise_on_error=False
            )
        assert result.is_error and calls == [] and api.reviews == []

    async def test_bad_namespace_type_refuses_the_call(self):
        calls = []
        mcp = _server(FakeAuthorizationApi(ALLOW_ALICE), {"sub": "alice"}, calls)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "execute_tool",
                {"tool_name": "delete_training_job", "arguments": {"name": "j", "namespace": 3}},
                raise_on_error=False,
            )
        assert result.is_error and calls == []


def test_builder_maps_each_registered_tool_to_its_namespace_resolver():
    from fastmcp.server.auth.providers.jwt import JWTVerifier

    import kubeflow_mcp.trainer as trainer
    from kubeflow_mcp.common import utils
    from kubeflow_mcp.core.authz import build_authz_middleware

    middleware = build_authz_middleware(
        AuthzConfig(mode="sar"),
        {"trainer": trainer},
        JWTVerifier(jwks_uri="https://issuer.invalid/jwks.json"),
        {"inspect_controller", "list_training_jobs", "get_runtime"},
    )
    assert set(middleware._permissions) == {
        "inspect_controller",
        "list_training_jobs",
        "get_runtime",
    }
    assert "include_packages" in middleware._bool_params["get_runtime"]
    assert middleware._resolvers["inspect_controller"] is _controller_namespace
    assert middleware._resolvers["list_training_jobs"] is utils.get_trainer_effective_namespace
    assert "include_packages" not in middleware._bool_params.get("list_training_jobs", ())


def test_every_client_with_namespaced_permissions_has_a_namespace_resolver():
    """Without one, a call that omits namespace cannot be checked and is refused."""
    import importlib

    from kubeflow_mcp.core.authz import _namespace_resolvers
    from kubeflow_mcp.core.server import CLIENT_MODULES

    resolvers = _namespace_resolvers()
    for client in CLIENT_MODULES:
        module = importlib.import_module(f"kubeflow_mcp.{client}")
        permissions = getattr(module, "CLIENT_TOOL_PERMISSIONS", {})  # stubs have no tools
        if any(not p.cluster_wide for perms in permissions.values() for p in perms):
            assert client in resolvers, client


def _pipelines_middleware(pipelines: bool, api=None, monkeypatch=None):
    from fastmcp.server.auth.providers.jwt import JWTVerifier

    import kubeflow_mcp.pipelines as pipelines_client
    from kubeflow_mcp.core.authz import build_authz_middleware

    if monkeypatch is not None:
        from kubeflow_mcp.common import utils

        monkeypatch.setattr(utils, "get_authorization_api", lambda: api)
    return build_authz_middleware(
        AuthzConfig(mode="sar", pipelines=pipelines, cache_ttl=0),
        {"pipelines": pipelines_client},
        JWTVerifier(jwks_uri="https://issuer.invalid/jwks.json"),
        {t.__name__ for t in pipelines_client.TOOLS},
    )


class TestPipelinesOptIn:
    def test_off_by_default_keeps_only_the_pod_log_checks(self):
        assert AuthzConfig().pipelines is False
        middleware = _pipelines_middleware(pipelines=False)
        assert middleware._permissions["stop_pipeline_run"] == ()
        assert {p.resource for p in middleware._permissions["get_pipeline_logs"]} == {
            "pods",
            "pods/log",
        }

    def test_on_checks_what_the_pipelines_api_server_checks(self):
        middleware = _pipelines_middleware(pipelines=True)
        assert middleware._permissions["stop_pipeline_run"] == (
            ToolPermission("get", "pipelines.kubeflow.org", "runs"),
            ToolPermission("terminate", "pipelines.kubeflow.org", "runs"),
        )
        assert {p.resource for p in middleware._permissions["get_pipeline_logs"]} == {
            "pods",
            "pods/log",
            "runs",
        }

    def test_every_pipelines_tool_is_covered(self):
        import kubeflow_mcp.pipelines as pipelines_client

        tools = {t.__name__ for t in pipelines_client.TOOLS}
        assert set(pipelines_client.PIPELINES_API_PERMISSIONS) == tools
        read_only = {
            name
            for name, a in pipelines_client.CLIENT_TOOL_ANNOTATIONS.items()
            if a.get("readOnlyHint")
        }
        for tool, perms in pipelines_client.PIPELINES_API_PERMISSIONS.items():
            reads = all(p.verb in {"get", "list"} for p in perms)
            assert reads == (tool in read_only), tool

    @pytest.mark.parametrize(
        ("arguments", "needed"),
        [
            ({"pipeline": "p"}, {("get", "pipelines"), ("list", "pipelines"), ("create", "runs")}),
            (
                {"pipeline": "p", "version": "v1", "experiment": "e"},
                {
                    ("get", "pipelines"),
                    ("list", "pipelines"),
                    ("get", "experiments"),
                    ("list", "experiments"),
                    ("create", "runs"),
                },
            ),
        ],
    )
    def test_create_run_checks_the_lookups_the_call_makes(self, arguments, needed):
        import kubeflow_mcp.pipelines as pipelines_client

        checks = required_checks(
            pipelines_client.PIPELINES_API_PERMISSIONS["create_pipeline_run"],
            {**arguments, "namespace": "team-a"},
            _default_namespace,
        )
        assert {(c.permission.verb, c.permission.resource) for c in checks} == needed
        assert {c.namespace for c in checks} == {"team-a"}

    @pytest.mark.parametrize(("namespace", "runs"), [("team-a", True), ("team-b", False)])
    async def test_caller_is_held_to_their_pipelines_rolebinding(
        self, monkeypatch, namespace, runs
    ):
        from kubeflow_mcp.core import authz

        api = FakeAuthorizationApi(
            {("alice", "get", "runs", "team-a"), ("alice", "terminate", "runs", "team-a")}
        )
        monkeypatch.setattr(authz, "_verified_claims", lambda: {"sub": "alice"})
        middleware = _pipelines_middleware(pipelines=True, api=api, monkeypatch=monkeypatch)
        calls = []
        mcp = FastMCP("authz-pipelines-test")

        @mcp.tool()
        def stop_pipeline_run(
            run_id: str, namespace: str | None = None, confirmed: bool = False
        ) -> dict:
            calls.append((run_id, namespace))
            return {"stopped": run_id}

        mcp.add_middleware(middleware)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "stop_pipeline_run", {"run_id": "r1", "namespace": namespace}, raise_on_error=False
            )
        assert result.is_error is not runs
        assert calls == ([("r1", namespace)] if runs else [])
