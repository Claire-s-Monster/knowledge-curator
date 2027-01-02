"""Tests for webhook server and handlers."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from knowledge_curator.config import Settings
from knowledge_curator.core.models import TaskPriority, TaskType
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.database.repository import Repository
from knowledge_curator.webhooks.handlers import HandleResult, WebhookHandlers
from knowledge_curator.webhooks.models import WebhookEvent, WebhookEventType
from knowledge_curator.webhooks.server import WebhookServer


@pytest.fixture
async def task_queue(tmp_path: Path) -> TaskQueue:
    """Create a task queue with test database."""
    db_path = tmp_path / "test_webhooks.db"
    repo = Repository(db_path)
    await repo.connect()

    settings = Settings(db_path=db_path, log_level="DEBUG")
    queue = TaskQueue(repo, settings)
    yield queue
    await repo.close()


@pytest.fixture
def webhook_handlers(task_queue: TaskQueue) -> WebhookHandlers:
    """Create webhook handlers with task queue."""
    return WebhookHandlers(task_queue)


class TestWebhookHandlers:
    """Tests for WebhookHandlers class."""

    @pytest.mark.asyncio
    async def test_handle_learning_staged(
        self, webhook_handlers: WebhookHandlers, task_queue: TaskQueue
    ) -> None:
        """Test handling learning.staged events."""
        event = WebhookEvent(
            event_type=WebhookEventType.LEARNING_STAGED,
            payload={
                "entry_id": "entry-123",
                "content": {"pattern": "test pattern", "solution": "test solution"},
                "source": "session-intelligence",
                "session_id": "session-456",
                "metadata": {"key": "value"},
            },
            timestamp=datetime.now(UTC),
            webhook_id="wh-001",
        )

        task_id = (await webhook_handlers.handle_event(event)).task_id

        assert task_id is not None
        task = await task_queue.repo.get_task(task_id)
        assert task is not None
        assert task.task_type == TaskType.REVIEW_STAGED
        assert task.priority == TaskPriority.HIGH
        assert task.payload["entry_id"] == "entry-123"
        assert task.payload["webhook_id"] == "wh-001"

    @pytest.mark.asyncio
    async def test_handle_outcome_reported(
        self, webhook_handlers: WebhookHandlers, task_queue: TaskQueue
    ) -> None:
        """Test handling outcome.reported events."""
        event = WebhookEvent(
            event_type=WebhookEventType.OUTCOME_REPORTED,
            payload={
                "session_id": "session-789",
                "knowledge_id": "uckn-entry-001",
                "outcome": "success",
                "notes": "Pattern worked well",
                "context": {"file": "main.py"},
            },
            timestamp=datetime.now(UTC),
            webhook_id="wh-002",
        )

        task_id = (await webhook_handlers.handle_event(event)).task_id

        assert task_id is not None
        task = await task_queue.repo.get_task(task_id)
        assert task is not None
        assert task.task_type == TaskType.PROCESS_FEEDBACK
        assert task.priority == TaskPriority.NORMAL
        assert task.payload["knowledge_id"] == "uckn-entry-001"
        assert task.payload["outcome"] == "success"

    @pytest.mark.asyncio
    async def test_handle_curation_requested(
        self, webhook_handlers: WebhookHandlers, task_queue: TaskQueue
    ) -> None:
        """Test handling curation.requested events."""
        event = WebhookEvent(
            event_type=WebhookEventType.CURATION_REQUESTED,
            payload={
                "entry_id": "entry-456",
                "reason": "Unclear if this is a duplicate",
                "requester": "user@example.com",
                "priority": "high",
            },
            timestamp=datetime.now(UTC),
            webhook_id="wh-003",
        )

        task_id = (await webhook_handlers.handle_event(event)).task_id

        assert task_id is not None
        task = await task_queue.repo.get_task(task_id)
        assert task is not None
        assert task.task_type == TaskType.MANUAL_REVIEW
        assert task.priority == TaskPriority.HIGH
        assert task.payload["reason"] == "Unclear if this is a duplicate"

    @pytest.mark.asyncio
    async def test_handle_curation_critical_priority(
        self, webhook_handlers: WebhookHandlers, task_queue: TaskQueue
    ) -> None:
        """Test that critical priority is respected."""
        event = WebhookEvent(
            event_type=WebhookEventType.CURATION_REQUESTED,
            payload={
                "entry_id": "entry-789",
                "reason": "Urgent review needed",
                "requester": "admin",
                "priority": "critical",
            },
            timestamp=datetime.now(UTC),
            webhook_id="wh-004",
        )

        task_id = (await webhook_handlers.handle_event(event)).task_id

        assert task_id is not None
        task = await task_queue.repo.get_task(task_id)
        assert task is not None
        assert task.priority == TaskPriority.CRITICAL

    @pytest.mark.asyncio
    async def test_handle_unknown_event_type(
        self, webhook_handlers: WebhookHandlers
    ) -> None:
        """Test that unknown event types raise ValueError."""
        # Create event with mocked unknown type
        event = MagicMock(spec=WebhookEvent)
        event.event_type = "unknown.event"

        with pytest.raises(ValueError, match="Unknown event type"):
            await webhook_handlers.handle_event(event)


class TestWebhookServer:
    """Tests for WebhookServer using TestClient."""

    @pytest.fixture
    def mock_daemon(self, tmp_path: Path) -> MagicMock:
        """Create a mock daemon for testing."""
        daemon = MagicMock()
        daemon.settings = Settings(
            db_path=tmp_path / "test.db",
            webhook_host="127.0.0.1",
            webhook_port=4005,
            log_level="DEBUG",
        )
        daemon.task_queue = MagicMock()
        daemon.task_queue.enqueue = AsyncMock(return_value="task-123")
        daemon.health_check = AsyncMock(
            return_value={
                "status": "healthy",
                "database": "connected",
                "queue": {"pending": 5},
            }
        )
        return daemon

    def test_health_endpoint(self, mock_daemon: MagicMock) -> None:
        """Test health check endpoint."""
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["database"] == "connected"
        assert "uptime_seconds" in data

    def test_status_endpoint(self, mock_daemon: MagicMock) -> None:
        """Test detailed status endpoint."""
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            response = client.get("/status")

        assert response.status_code == 200
        data = response.json()
        assert "version" in data
        assert "config" in data
        assert data["config"]["webhook_port"] == 4005

    def test_webhook_endpoint_valid_event(self, mock_daemon: MagicMock) -> None:
        """Test webhook endpoint with valid event."""
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            # Patch handlers after lifespan starts
            server.handlers = MagicMock()
            server.handlers.handle_event = AsyncMock(
                return_value=HandleResult(task_id="task-456")
            )

            response = client.post(
                "/webhooks/curator",
                json={
                    "event_type": "learning.staged",
                    "payload": {
                        "entry_id": "entry-123",
                        "content": {"test": "data"},
                    },
                    "timestamp": "2026-01-04T12:00:00Z",
                    "webhook_id": "wh-test",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "accepted"
        assert data["task_id"] == "task-456"

    def test_webhook_endpoint_invalid_payload(self, mock_daemon: MagicMock) -> None:
        """Test webhook endpoint with invalid payload."""
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            response = client.post(
                "/webhooks/curator",
                json={
                    "invalid": "payload",
                },
            )

        assert response.status_code == 200  # Returns 200 with rejected status
        data = response.json()
        assert data["status"] == "rejected"
        assert "error" in data

    def test_webhook_unhandled_type_ignored_bridge_format(
        self, mock_daemon: MagicMock
    ) -> None:
        """Well-formed event of an unhandled type is ignored, not rejected."""
        server = WebhookServer(mock_daemon)
        messages: list[str] = []
        sink_id = logger.add(messages.append, level="WARNING")

        try:
            with TestClient(server.app) as client:
                server.handlers = MagicMock()
                server.handlers.handle_event = AsyncMock(return_value="task-x")

                response = client.post(
                    "/webhooks/curator",
                    json={
                        "type": "learning.promoted",
                        "data": {"entry_id": "e-1"},
                        "timestamp": "2026-01-04T12:00:00Z",
                    },
                )
        finally:
            logger.remove(sink_id)

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ignored"
        assert data["task_id"] is None
        assert "learning.promoted" in data["error"]
        server.handlers.handle_event.assert_not_called()
        mock_daemon.task_queue.enqueue.assert_not_called()
        assert any(
            "Ignoring unhandled webhook event type 'learning.promoted'" in m
            for m in messages
        )

    def test_webhook_unhandled_type_ignored_alias_format(
        self, mock_daemon: MagicMock
    ) -> None:
        """The event_type/payload alias form is also ignored."""
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            server.handlers = MagicMock()
            server.handlers.handle_event = AsyncMock(return_value="task-x")

            response = client.post(
                "/webhooks/curator",
                json={
                    "event_type": "learning.promoted",
                    "payload": {"entry_id": "e-1"},
                    "timestamp": "2026-01-04T12:00:00Z",
                },
            )

        assert response.status_code == 200
        assert response.json()["status"] == "ignored"
        server.handlers.handle_event.assert_not_called()
        mock_daemon.task_queue.enqueue.assert_not_called()

    def test_webhook_malformed_known_type_still_rejected(
        self, mock_daemon: MagicMock
    ) -> None:
        """Handled type with missing timestamp stays rejected, not ignored."""
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            response = client.post(
                "/webhooks/curator",
                json={
                    "type": "learning.staged",
                    "data": {"entry_id": "e-1", "content": {}},
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "rejected"
        assert "validation errors" in data["error"]

    @staticmethod
    def _post_with_error(mock_daemon: MagicMock, error: Exception) -> Any:
        server = WebhookServer(mock_daemon)
        with TestClient(server.app) as client:
            server.handlers = MagicMock()
            server.handlers.handle_event = AsyncMock(side_effect=error)
            return client.post(
                "/webhooks/curator",
                json={
                    "event_type": "learning.staged",
                    "payload": {"entry_id": "e-1", "content": {}},
                    "timestamp": "2026-01-04T12:00:00Z",
                    "webhook_id": "wh-test",
                },
            )

    @pytest.mark.parametrize("message", ["database is locked", "database is busy"])
    def test_webhook_sqlite_busy_returns_503(
        self, mock_daemon: MagicMock, message: str
    ) -> None:
        """Lock contention means nothing was saved: answer retryably."""
        response = self._post_with_error(
            mock_daemon, sqlite3.OperationalError(message)
        )

        assert response.status_code == 503
        assert response.headers["retry-after"] == "1"

    def test_webhook_other_sqlite_error_stays_error(
        self, mock_daemon: MagicMock
    ) -> None:
        response = self._post_with_error(
            mock_daemon, sqlite3.OperationalError("no such table: task_queue")
        )

        assert response.status_code == 200
        assert response.json()["status"] == "error"

    @pytest.mark.parametrize("message", ["database is locked", "database is busy"])
    def test_dlq_retry_sqlite_busy_returns_503(
        self, mock_daemon: MagicMock, message: str
    ) -> None:
        mock_daemon.repository = MagicMock()
        mock_daemon.repository.retry_from_dlq = AsyncMock(
            side_effect=sqlite3.OperationalError(message)
        )
        server = WebhookServer(mock_daemon)
        with TestClient(server.app) as client:
            response = client.post("/dlq/dlq-1/retry")

        assert response.status_code == 503
        assert response.headers["retry-after"] == "1"

    def test_dlq_retry_other_sqlite_error_is_500(self, mock_daemon: MagicMock) -> None:
        mock_daemon.repository = MagicMock()
        mock_daemon.repository.retry_from_dlq = AsyncMock(
            side_effect=sqlite3.OperationalError("no such table: dead_letter_queue")
        )
        server = WebhookServer(mock_daemon)
        with TestClient(server.app, raise_server_exceptions=False) as client:
            response = client.post("/dlq/dlq-1/retry")

        assert response.status_code == 500

    def test_webhook_endpoint_no_handlers(self, mock_daemon: MagicMock) -> None:
        """Test webhook endpoint when handlers not initialized."""
        # Set task_queue to None so handlers won't be created
        mock_daemon.task_queue = None
        server = WebhookServer(mock_daemon)

        with TestClient(server.app) as client:
            response = client.post(
                "/webhooks/curator",
                json={
                    "event_type": "learning.staged",
                    "payload": {"entry_id": "test", "content": {}},
                    "timestamp": "2026-01-04T12:00:00Z",
                    "webhook_id": "wh-test",
                },
            )

        assert response.status_code == 503
        assert "not ready" in response.json()["detail"]
