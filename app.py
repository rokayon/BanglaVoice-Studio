"""Entry point for the voicepipe server."""

from server import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn
    import os

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="localhost", port=port)
