"""
Batch processor for forming time windows (tumbling windows).

Collects events into time-based batches for processing by AI models.

Architecture reference: Section 3.1, Component 2 (Batch Processor).
"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TimeWindow:
    """Represents a single time window of events."""

    start_time: datetime
    end_time: datetime
    events: list[dict]

    @property
    def duration_seconds(self) -> float:
        return (self.end_time - self.start_time).total_seconds()

    @property
    def event_count(self) -> int:
        return len(self.events)

    def events_by_agent(self) -> dict[str, list[dict]]:
        """Group events by agent (source host)."""
        grouped = defaultdict(list)
        for event in self.events:
            agent_id = event.get("agent", {}).get("id", "unknown")
            grouped[agent_id].append(event)
        return dict(grouped)


class BatchProcessor:
    """
    Forms tumbling time windows from a stream of events.

    Collects events and groups them into non-overlapping windows
    of a fixed duration. Each window is then passed to the AI
    pipeline for analysis.

    Usage:
        processor = BatchProcessor(window_seconds=60)
        for event in event_stream:
            windows = processor.add_event(event)
            for window in windows:
                pipeline.process(window)
    """

    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = window_seconds
        self._current_window_start: Optional[datetime] = None
        self._current_events: list[dict] = []
        self._windows_produced = 0

    def _parse_timestamp(self, event: dict) -> datetime:
        """Parse event timestamp to datetime."""
        ts = event.get("timestamp", "")
        if isinstance(ts, datetime):
            return ts
        try:
            if ts.endswith("Z"):
                ts = ts[:-1] + "+00:00"
            return datetime.fromisoformat(ts)
        except (ValueError, AttributeError):
            return datetime.now(timezone.utc)

    def add_event(self, event: dict) -> list[TimeWindow]:
        """
        Add an event and return any completed time windows.

        Args:
            event: Wazuh event dict with 'timestamp' field.

        Returns:
            List of completed TimeWindow objects (usually 0 or 1).
        """
        event_time = self._parse_timestamp(event)
        completed_windows = []

        if self._current_window_start is None:
            self._current_window_start = event_time
            self._current_events = [event]
            return completed_windows

        elapsed = (event_time - self._current_window_start).total_seconds()

        if elapsed >= self.window_seconds:
            window = TimeWindow(
                start_time=self._current_window_start,
                end_time=event_time,
                events=list(self._current_events),
            )
            completed_windows.append(window)
            self._windows_produced += 1
            logger.debug(
                "Window #%d completed: %d events in %.1fs",
                self._windows_produced, window.event_count, window.duration_seconds,
            )

            self._current_window_start = event_time
            self._current_events = [event]
        else:
            self._current_events.append(event)

        return completed_windows

    def add_batch(self, events: list[dict]) -> list[TimeWindow]:
        """Add a batch of events and return all completed windows."""
        windows = []
        for event in events:
            windows.extend(self.add_event(event))
        return windows

    def flush(self) -> Optional[TimeWindow]:
        """Flush the current incomplete window."""
        if self._current_events and self._current_window_start:
            last_time = self._parse_timestamp(self._current_events[-1])
            window = TimeWindow(
                start_time=self._current_window_start,
                end_time=last_time,
                events=list(self._current_events),
            )
            self._current_events = []
            self._current_window_start = None
            self._windows_produced += 1
            return window
        return None

    @property
    def pending_events(self) -> int:
        return len(self._current_events)

    @property
    def total_windows_produced(self) -> int:
        return self._windows_produced
