"""Frontend config endpoint -- exposes relevant config values to the UI."""

from flask import jsonify

from backend.api.v1 import v1_bp
from config.ConfigConst import RUL_CLIP


@v1_bp.route("/config", methods=["GET"])
def get_config():
    return jsonify({
        "rulClip": RUL_CLIP,
    }), 200
