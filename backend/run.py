"""Dev server entry point. Run with: python -m backend.run"""
from backend import create_app
from config.ConfigConst import SERVER_HOST, SERVER_PORT, DEBUG

if __name__ == "__main__":
    app = create_app()
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=DEBUG)
