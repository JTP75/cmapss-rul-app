"""v1 API blueprint — registers all /api/v1/* route modules."""
from flask import Blueprint

v1_bp = Blueprint("v1", __name__, url_prefix="/api/v1")

from backend.api.v1 import predict, train, models, datasets, jobs, config  # noqa: E402, F401
