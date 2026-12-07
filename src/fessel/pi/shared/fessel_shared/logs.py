"""Process-wide logging setup shared by the Pi processes.

Every process logs one JSON-ish line per record to stderr (journald). Library
loggers that report each request at INFO are capped at WARNING here: httpx
logs every request it sends ("HTTP Request: PUT ... 204"), which turned the
video snapshot push and supervisor's Jetson poll into a line every few
seconds. Our own code logs the failures that matter.
"""

from __future__ import annotations

import logging

LOG_FORMAT = '{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}'

# Third-party loggers that log routine per-request traffic at INFO.
QUIET_LOGGERS = ("httpx", "httpcore")


def configure_logging(level: int = logging.INFO) -> None:
  logging.basicConfig(level=level, format=LOG_FORMAT)
  for name in QUIET_LOGGERS:
    logging.getLogger(name).setLevel(logging.WARNING)
