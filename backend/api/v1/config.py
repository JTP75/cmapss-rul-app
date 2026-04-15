"""Frontend config endpoint -- exposes relevant config values to the UI."""

from flask import jsonify

from backend.api.v1 import v1_bp
from config.ConfigConst import RUL_CLIP, PHM_A1, PHM_A2


@v1_bp.route("/config", methods=["GET"])
def get_config():
    return jsonify({
        "rulClip": RUL_CLIP,
        "phmA1": PHM_A1,
        "phmA2": PHM_A2,
    }), 200
