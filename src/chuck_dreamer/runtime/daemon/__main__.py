"""``python -m chuck_dreamer.runtime.daemon CONFIG.yaml``: start the daemon from
an already composed config. ``python main.py daemon`` is the one for people."""

import logging
import sys

from omegaconf import DictConfig, OmegaConf

from .launch import _EOF_FLAG, serve

if __name__ == "__main__":
  logging.basicConfig(level=logging.INFO)
  cfg = OmegaConf.load(sys.argv[1])
  assert isinstance(cfg, DictConfig)
  serve(cfg, exit_on_stdin_eof=_EOF_FLAG in sys.argv[2:])
