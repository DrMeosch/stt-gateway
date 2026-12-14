"""Run the gateway: python -m stt_gateway"""

import logging

import uvicorn

from . import config
from .app import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Every request to parakeet-server would be logged; the gateway logs each piece itself.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = config.load()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_config=None)


if __name__ == "__main__":
    main()
