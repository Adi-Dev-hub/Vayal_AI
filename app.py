"""Root entrypoint preserving `python app.py` and `uvicorn app:app`."""

from backend.app.main import app, create_app

__all__ = ["app", "create_app"]

if __name__ == "__main__":
    import uvicorn

    print("Starting Vayal AI (വയൽ AI) — Your Intelligent Farming Companion on http://localhost:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
