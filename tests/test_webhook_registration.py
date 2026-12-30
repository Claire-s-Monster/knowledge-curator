"""Tests for knowledge-bridge webhook registration."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from knowledge_curator.clients import KnowledgeBridgeClient
from knowledge_curator.config import Settings
from knowledge_curator.daemon import CuratorDaemon
from knowledge_curator.webhooks.registration import (
    ensure_webhook_registration,
    normalize_endpoint,
)

ENDPOINT = "http://127.0.0.1:4005/webhooks/curator"
EVENTS = ["learning.staged", "outcome.reported", "curation.requested"]


def row(
    id_: str = "wh-1",
    *,
    subscriber: str = "curator",
    endpoint: str = ENDPOINT,
    events: list[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": id_,
        "subscriber": subscriber,
        "endpoint": endpoint,
        "events": list(EVENTS) if events is None else events,
        **extra,
    }


def make_bridge(rows: list[dict[str, Any]] | None) -> MagicMock:
    bridge = MagicMock()
    bridge.list_webhooks = AsyncMock(return_value=rows)
    bridge.register_webhook = AsyncMock(return_value="wh-new")
    bridge.unregister_webhook = AsyncMock(return_value=True)
    return bridge


async def ensure(bridge: MagicMock) -> str | None:
    return await ensure_webhook_registration(
        bridge, subscriber="curator", endpoint=ENDPOINT, events=EVENTS
    )


class TestEnsureWebhookRegistration:
    async def test_no_rows_registers_once(self) -> None:
        bridge = make_bridge([])
        assert await ensure(bridge) == "wh-new"
        bridge.register_webhook.assert_awaited_once_with(
            subscriber="curator", events=EVENTS, endpoint=ENDPOINT
        )
        bridge.unregister_webhook.assert_not_awaited()

    async def test_matching_row_reordered_events_is_noop(self) -> None:
        bridge = make_bridge([row(events=list(reversed(EVENTS)), active=True)])
        assert await ensure(bridge) == "wh-1"
        bridge.register_webhook.assert_not_awaited()
        bridge.unregister_webhook.assert_not_awaited()

    async def test_stale_events_replaced(self) -> None:
        stale = ["learning.staged", "learning.promoted", "outcome.reported"]
        bridge = make_bridge([row(events=stale)])
        assert await ensure(bridge) == "wh-new"
        bridge.unregister_webhook.assert_awaited_once_with("wh-1")
        bridge.register_webhook.assert_awaited_once()

    async def test_inactive_row_replaced(self) -> None:
        bridge = make_bridge([row(active=False)])
        assert await ensure(bridge) == "wh-new"
        bridge.unregister_webhook.assert_awaited_once_with("wh-1")
        bridge.register_webhook.assert_awaited_once()

    async def test_duplicates_collapsed(self) -> None:
        bridge = make_bridge([row("wh-1"), row("wh-2")])
        assert await ensure(bridge) == "wh-1"
        bridge.unregister_webhook.assert_awaited_once_with("wh-2")
        bridge.register_webhook.assert_not_awaited()

    async def test_other_subscriber_or_endpoint_untouched(self) -> None:
        bridge = make_bridge(
            [
                row("wh-a", subscriber="other"),
                row("wh-b", endpoint="http://elsewhere/hook"),
            ]
        )
        assert await ensure(bridge) == "wh-new"
        bridge.unregister_webhook.assert_not_awaited()
        bridge.register_webhook.assert_awaited_once()

    async def test_list_failure_returns_none(self) -> None:
        bridge = make_bridge(None)
        assert await ensure(bridge) is None
        bridge.register_webhook.assert_not_awaited()

    async def test_unregister_failure_still_returns_new_id(self) -> None:
        bridge = make_bridge([row(active=False)])
        bridge.unregister_webhook.return_value = False
        assert await ensure(bridge) == "wh-new"
        bridge.register_webhook.assert_awaited_once()

    async def test_register_failure_deletes_nothing(self) -> None:
        bridge = make_bridge([row(active=False)])
        bridge.register_webhook.return_value = None
        assert await ensure(bridge) is None
        bridge.unregister_webhook.assert_not_awaited()

    async def test_healthy_kept_duplicates_deleted(self) -> None:
        bridge = make_bridge([row("wh-1"), row("wh-2", active=False)])
        assert await ensure(bridge) == "wh-1"
        bridge.unregister_webhook.assert_awaited_once_with("wh-2")
        bridge.register_webhook.assert_not_awaited()

    async def test_active_duplicate_delete_fails_returns_none(self) -> None:
        bridge = make_bridge([row("wh-1"), row("wh-2")])
        bridge.unregister_webhook.return_value = False
        assert await ensure(bridge) is None
        bridge.register_webhook.assert_not_awaited()

    async def test_inactive_duplicate_delete_fails_still_ok(self) -> None:
        bridge = make_bridge([row("wh-1"), row("wh-2", active=False)])
        bridge.unregister_webhook.return_value = False
        assert await ensure(bridge) == "wh-1"

    async def test_active_stale_delete_fails_after_register_returns_none(
        self,
    ) -> None:
        stale = ["learning.staged"]
        bridge = make_bridge([row(events=stale)])
        bridge.unregister_webhook.return_value = False
        assert await ensure(bridge) is None
        bridge.register_webhook.assert_awaited_once()

    async def test_register_happens_before_delete(self) -> None:
        bridge = make_bridge([row(active=False)])
        order: list[str] = []

        async def reg(**_: Any) -> str:
            order.append("register")
            return "wh-new"

        async def unreg(_: str) -> bool:
            order.append("unregister")
            return True

        bridge.register_webhook = reg
        bridge.unregister_webhook = unreg
        assert await ensure(bridge) == "wh-new"
        assert order == ["register", "unregister"]

    @pytest.mark.parametrize(
        "variant",
        [
            "HTTP://127.0.0.1:4005/webhooks/curator/",
            "http://127.0.0.1:4005/webhooks/curator/",
        ],
    )
    async def test_endpoint_normalised_match(self, variant: str) -> None:
        bridge = make_bridge([row(endpoint=variant)])
        assert await ensure(bridge) == "wh-1"
        bridge.register_webhook.assert_not_awaited()

    async def test_default_port_and_host_case_normalised(self) -> None:
        bridge = make_bridge([row(endpoint="http://Curator.Example:80/hook/")])
        got = await ensure_webhook_registration(
            bridge,
            subscriber="curator",
            endpoint="http://curator.example/hook",
            events=EVENTS,
        )
        assert got == "wh-1"
        bridge.register_webhook.assert_not_awaited()

    async def test_https_default_port_dropped(self) -> None:
        assert normalize_endpoint("HTTPS://A.B:443/x/") == "https://a.b/x"
        assert normalize_endpoint("http://a.b:443/x") == "http://a.b:443/x"

    async def test_matching_row_without_id_returns_none(self) -> None:
        bad = row()
        del bad["id"]
        bridge = make_bridge([bad])
        assert await ensure(bridge) is None
        bridge.register_webhook.assert_not_awaited()


class TestWebhookEndpointSetting:
    def test_default_endpoint(self) -> None:
        assert Settings().webhook_endpoint == ENDPOINT

    @pytest.mark.parametrize("host", ["0.0.0.0", "::"])
    def test_wildcard_host_maps_to_loopback(self, host: str) -> None:
        assert Settings(webhook_host=host).webhook_endpoint == ENDPOINT

    def test_ipv6_host_bracketed(self) -> None:
        s = Settings(webhook_host="::1")
        assert s.webhook_endpoint == "http://[::1]:4005/webhooks/curator"

    def test_public_url_overrides(self) -> None:
        s = Settings(webhook_public_url="http://curator.example:9/hook")
        assert s.webhook_endpoint == "http://curator.example:9/hook"


class TestListWebhooksParsing:
    async def _list(self, payload: dict[str, Any]) -> list[dict[str, Any]] | None:
        client = KnowledgeBridgeClient()
        response = MagicMock()
        response.raise_for_status = MagicMock()
        response.json.return_value = payload
        http = AsyncMock()
        http.post.return_value = response
        with patch.object(client, "_get_client", AsyncMock(return_value=http)):
            return await client.list_webhooks()

    async def test_list_form(self) -> None:
        rows = [row()]
        assert await self._list({"status": "success", "result": rows}) == rows

    async def test_wrapped_form(self) -> None:
        rows = [row()]
        payload = {"status": "success", "result": {"webhooks": rows}}
        assert await self._list(payload) == rows

    async def test_unknown_wrapper_key_is_none(self) -> None:
        rows = [row()]
        payload = {"status": "success", "result": {"count": 1, "items": rows}}
        assert await self._list(payload) is None

    async def test_non_dict_rows_is_none(self) -> None:
        payload = {"status": "success", "result": [row(), "junk"]}
        assert await self._list(payload) is None

    async def test_single_row_dict_is_none(self) -> None:
        payload = {
            "status": "success",
            "result": {
                "id": "wh-1",
                "subscriber": "curator",
                "events": ["learning.staged"],
                "endpoint": "http://127.0.0.1:4005/webhooks/curator",
            },
        }
        assert await self._list(payload) is None

    async def test_garbage_is_none(self) -> None:
        assert await self._list({"status": "success", "result": "nope"}) is None

    async def test_error_status_is_none(self) -> None:
        assert await self._list({"status": "error", "error": "x"}) is None


class TestDaemonRegistrationLoop:
    async def test_retries_until_id(self) -> None:
        daemon = CuratorDaemon(Settings(webhook_auto_register=True))
        daemon.bridge_client = MagicMock()
        ensure_mock = AsyncMock(side_effect=[None, "wh-9"])
        sleep = AsyncMock()
        with (
            patch("knowledge_curator.daemon.ensure_webhook_registration", ensure_mock),
            patch("knowledge_curator.daemon.asyncio.sleep", sleep),
        ):
            await daemon._maintain_webhook_registration()
        assert ensure_mock.await_count == 2
        sleep.assert_awaited_once_with(5)
        assert ensure_mock.await_args is not None
        assert ensure_mock.await_args.kwargs["endpoint"] == ENDPOINT
        assert sorted(ensure_mock.await_args.kwargs["events"]) == sorted(EVENTS)

    async def test_exception_does_not_escape(self) -> None:
        daemon = CuratorDaemon(Settings())
        daemon.bridge_client = MagicMock()
        ensure_mock = AsyncMock(side_effect=[RuntimeError("boom"), "wh-1"])
        with (
            patch("knowledge_curator.daemon.ensure_webhook_registration", ensure_mock),
            patch("knowledge_curator.daemon.asyncio.sleep", AsyncMock()),
        ):
            await daemon._maintain_webhook_registration()
        assert ensure_mock.await_count == 2
