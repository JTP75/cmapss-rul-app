"""
backend/__init__.py — Flask application factory.
"""

import logging
import sys
from flask import Flask
from flasgger import Swagger


def create_app(test_config: dict | None = None) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        test_config: Optional dict of config overrides (used in pytest fixtures).
    """
    app = Flask(__name__, instance_relative_config=False)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # ------------------------------------------------------------------
    # App config
    # ------------------------------------------------------------------
    from config.ConfigConst import DB_PATH, DEBUG
    app.config["DATABASE"] = DB_PATH
    app.config["DEBUG"] = DEBUG

    if test_config:
        app.config.update(test_config)

    # ------------------------------------------------------------------
    # Database: migrations + seed
    # ------------------------------------------------------------------
    from backend.database.connection import init_app as db_init_app, get_db_standalone
    from backend.database.migrate import run_migrations
    from backend.database.seed import seed_cmapss_data

    db_init_app(app)

    with app.app_context():
        db_path = app.config["DATABASE"]
        conn = get_db_standalone(db_path)
        try:
            run_migrations(conn)
            seed_cmapss_data(conn)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Swagger (Flasgger)
    # ------------------------------------------------------------------
    swagger_config = {
        "headers": [],
        "specs": [
            {
                "endpoint": "apispec_1",
                "route": "/apispec_1.json",
                "rule_filter": lambda rule: True,
                "model_filter": lambda tag: True,
            }
        ],
        "static_url_path": "/flasgger_static",
        "swagger_ui": True,
        "specs_route": "/apidocs",
    }
    swagger_template = {
        "info": {
            "title": "RUL Prediction API",
            "description": "Remaining Useful Life prediction for turbofan engines (CMAPSS dataset)",
            "version": "1.0.0",
        },
        "basePath": "/",
    }
    Swagger(app, config=swagger_config, template=swagger_template)

    # ------------------------------------------------------------------
    # Blueprints
    # ------------------------------------------------------------------
    from backend.api.v1 import v1_bp
    app.register_blueprint(v1_bp)

    return app
