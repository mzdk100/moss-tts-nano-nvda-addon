# Copyright (C) 2026
# Licensed under the Apache License, Version 2.0.

"""Open the MOSS-TTS-Nano voice manager from NVDA's Tools menu."""

import addonHandler
import globalPluginHandler
import globalVars
import gui
import wx
from logHandler import log

from synthDrivers._mossTtsNano import load_native, model_dirs
from synthDrivers._mossTtsNano.calibration import Calibration

from .manager import VoiceManager

addonHandler.initTranslation()


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self._item = None
		self._dialog = None
		self._calibration = None
		if globalVars.appArgs.secure:
			return
		self._tray = gui.mainFrame.sysTrayIcon
		self._menu = self._tray.toolsMenu
		self._item = self._menu.Append(wx.ID_ANY, _("MOSS-TTS-Nano &settings and voices..."))
		self._tray.Bind(wx.EVT_MENU, self._open, self._item)
		try:
			load_native()
			models = model_dirs()
			if models:
				self._calibration = Calibration(models)
		except (ImportError, OSError):
			log.warning("Could not start MOSS-TTS-Nano calibration", exc_info=True)

	def _open(self, event):
		if self._dialog is not None:
			self._dialog.Raise()
			return
		gui.mainFrame.prePopup()
		try:
			with VoiceManager(gui.mainFrame) as dialog:
				self._dialog = dialog
				dialog.ShowModal()
		finally:
			self._dialog = None
			gui.mainFrame.postPopup()

	def terminate(self, *args, **kwargs):
		if self._dialog is not None:
			self._dialog.Close()
		if self._item is not None:
			self._tray.Unbind(wx.EVT_MENU, id=self._item.GetId())
			self._menu.DestroyItem(self._item)
		if self._calibration is not None:
			self._calibration.stop()
		super().terminate(*args, **kwargs)
