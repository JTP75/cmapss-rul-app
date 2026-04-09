"""
connection.py — SQLite connection management.

Within a Flask request context, get_db() returns a request-scoped connection
(cached on Flask's `g`). Outside a request context (migrations, seeding,
background threads), use get_db_standalone() and close it manually.
"""

import sqlite3
import os
import logging
from config.ConfigConst import DB_PATH as _DEFAULT_DB_PATH

logger = logging.getLogger(__name__)


def _make_connection(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def get_db() -> sqlite3.Connection:
    """Return a request-scoped SQLite connection. Must be called inside a Flask app context."""
    from flask import g, current_app
    if "db" not in g:
        db_path = current_app.config.get("DATABASE", _DEFAULT_DB_PATH)
        g.db = _make_connection(db_path)
    return g.db


def close_db(e=None) -> None:
    """Teardown function — registered on the Flask app to close the request-scoped connection."""
    from flask import g
    db = g.pop("db", None)
    if db is not None:
        db.close()


def get_db_standalone(path: str = _DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a new SQLite connection for use outside a Flask request context."""
    return _make_connection(path)


def init_app(app) -> None:
    """Register close_db as the Flask app teardown handler."""
    app.teardown_appcontext(close_db)
