# -*- coding: utf-8 -*-
"""
VietLabor AI - Neo4j Connector
Provides robust, thread-safe database connection management for Neo4j.
Features TTL-cached health-checks, immediate error invalidation, graceful offline fallbacks,
and connection pooling.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, LiteralString, Optional, cast

from config.settings import (
    NEO4J_DATABASE,
    NEO4J_ENABLED,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
)

logger = logging.getLogger(__name__)

_GLOBAL_CONNECTOR: Optional[Neo4jConnector] = None
DEFAULT_HEALTH_TTL_SECONDS: float = 30.0


class Neo4jConnector:
    """Manages connections and transactions to the Neo4j Knowledge Graph."""

    def __init__(
        self,
        uri: str = NEO4J_URI,
        user: str = NEO4J_USER,
        password: str = NEO4J_PASSWORD,
        database: str = NEO4J_DATABASE,
        enabled: bool = NEO4J_ENABLED,
        ttl_seconds: float = DEFAULT_HEALTH_TTL_SECONDS,
        time_fn: Optional[Callable[[], float]] = None,
    ):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self.enabled = enabled
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._time_fn = time_fn
        self._health_lock = threading.RLock()
        self._driver: Any = None
        self._connected: bool = False
        self._verified_driver_id: Optional[int] = None
        self._last_verified_at: Optional[float] = None
        self._cached_available: Optional[bool] = None

        if self.enabled:
            self._initialize_driver()

    def _now(self) -> float:
        if self._time_fn is not None:
            return float(self._time_fn())
        return time.monotonic()

    def invalidate_health_cache(self) -> None:
        """Invalidates the cached connectivity check so the next check re-verifies."""
        with self._health_lock:
            self._last_verified_at = None
            self._cached_available = None
            self._verified_driver_id = None

    def _initialize_driver(self) -> None:
        """Initializes the Neo4j driver if enabled and dependencies are present."""
        if not self.password or not self.password.strip():
            logger.error("NEO4J_PASSWORD must be provided through the environment before enabling Neo4j.")
            return
        with self._health_lock:
            try:
                import neo4j

                self._driver = neo4j.GraphDatabase.driver(
                    self.uri,
                    auth=(self.user, self.password),
                    max_connection_lifetime=3600,
                    max_connection_pool_size=50,
                    connection_acquisition_timeout=10.0,
                )
                self._driver.verify_connectivity()
                self._connected = True
                self._verified_driver_id = id(self._driver)
                self._cached_available = True
                self._last_verified_at = self._now()
                logger.info("Successfully connected to Neo4j Knowledge Graph at %s", self.uri)
            except ImportError:
                logger.warning("neo4j Python package not available. Neo4j connectivity disabled.")
                self._connected = False
                self._driver = None
                self.invalidate_health_cache()
            except Exception as e:
                logger.warning(
                    "Could not connect to Neo4j at %s: %s. Operating in vector-only mode.",
                    self.uri,
                    e,
                )
                self._connected = False
                self._driver = None
                self.invalidate_health_cache()

    def is_available(self, force_refresh: bool = False) -> bool:
        """Checks if the Neo4j driver is active and verified, using a thread-safe TTL cache."""
        if not self._driver or not self._connected:
            return False

        with self._health_lock:
            if not self._driver or not self._connected:
                return False

            driver_id = id(self._driver)
            now = self._now()
            if (
                not force_refresh
                and self._cached_available is not None
                and self._last_verified_at is not None
                and self._verified_driver_id == driver_id
                and (now - self._last_verified_at) < self.ttl_seconds
            ):
                return self._cached_available

            try:
                self._driver.verify_connectivity()
                self._connected = True
                self._verified_driver_id = driver_id
                self._cached_available = True
                self._last_verified_at = self._now()
                return True
            except Exception:
                self._connected = False
                self._verified_driver_id = driver_id
                self._cached_available = False
                self._last_verified_at = self._now()
                return False

    def is_connected(self) -> bool:
        """Backward-compatible alias for `is_available()` using the same TTL cache."""
        return self.is_available()

    def _handle_execution_error(self, error: Exception) -> None:
        """Invalidates health cache immediately when a query or write raises an error."""
        self.invalidate_health_cache()
        err_name = type(error).__name__.lower()
        if any(
            token in err_name
            for token in ("unavailable", "expired", "connection", "socket", "network", "oserror", "timeout")
        ) or isinstance(error, (ConnectionError, OSError, TimeoutError)):
            with self._health_lock:
                # Force next is_available() call to re-probe verify_connectivity()
                self._last_verified_at = None
                self._cached_available = None

    def run_query(self, cypher: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Executes a read Cypher query and returns the record results as a list of dicts.

        Args:
            cypher: The Cypher statement to run.
            parameters: Dictionary of query parameters.

        Returns:
            List of dictionaries representing matched records.
        """
        if not self.is_available() or not self._driver:
            logger.debug("Neo4j query skipped (database not connected).")
            return []

        try:
            with self._driver.session(database=self.database) as session:
                # Callers assemble fixed Cypher templates; user values stay in parameters.
                result = session.run(cast(LiteralString, cypher), parameters or {})
                return [record.data() for record in result]
        except Exception as e:
            self._handle_execution_error(e)
            logger.error("Error executing Cypher query: %s. Query: %s", e, cypher)
            return []

    def run_write_batch(self, cypher: str, batch: List[Dict[str, Any]]) -> int:
        """Executes a write query with a batch parameter list.

        Args:
            cypher: Cypher statement utilizing UNWIND $batch AS item.
            batch: List of dictionaries to ingest.

        Returns:
            Number of items processed.
        """
        if not batch:
            return 0
        if not self.is_available() or not self._driver:
            logger.warning("Cannot write to Neo4j (database not connected).")
            return 0

        try:
            with self._driver.session(database=self.database) as session:
                session.run(cast(LiteralString, cypher), {"batch": batch})
                return len(batch)
        except Exception as e:
            self._handle_execution_error(e)
            logger.error("Error executing batch write query: %s", e)
            return 0

    def close(self) -> None:
        """Closes the active Neo4j driver and resets cached health state."""
        with self._health_lock:
            if self._driver:
                try:
                    self._driver.close()
                finally:
                    self._driver = None
                    self._connected = False
                    self.invalidate_health_cache()
                    logger.info("Neo4j connection closed.")
            else:
                self._connected = False
                self.invalidate_health_cache()


def get_neo4j_connector() -> Neo4jConnector:
    """Returns the global singleton Neo4jConnector instance."""
    global _GLOBAL_CONNECTOR
    if _GLOBAL_CONNECTOR is None:
        _GLOBAL_CONNECTOR = Neo4jConnector()
    return _GLOBAL_CONNECTOR
