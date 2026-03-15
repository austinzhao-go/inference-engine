"""Entry point: python -m src.server"""

import logging
import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

from .server import app

uvicorn.run(app, host="0.0.0.0", port=8000)
