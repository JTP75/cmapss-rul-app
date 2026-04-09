"""uWSGI / production entry point."""
from backend import create_app

app = create_app()
