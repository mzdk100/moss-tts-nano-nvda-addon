# Copyright (C) 2026
# Licensed under the Apache License, Version 2.0.

"""Preserve the original voice index during an upgrade from older versions."""

from pathlib import Path
import shutil

import globalVars
from logHandler import log


def onInstall():
	config_dir = Path(globalVars.appArgs.configPath)
	old = config_dir / "mossTtsNano_voices.json"
	backup = config_dir / "mossTtsNanoVoices" / "legacy-voices.json"
	if old.is_file() and not backup.exists():
		try:
			backup.parent.mkdir(parents=True, exist_ok=True)
			shutil.copyfile(old, backup)
		except OSError:
			log.warning("Could not preserve the old MOSS-TTS-Nano voice index", exc_info=True)
