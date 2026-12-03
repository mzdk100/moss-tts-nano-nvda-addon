"""Accessible voice and language controls for MOSS-TTS-Nano."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import threading

import addonHandler
import config
import languageHandler
from logHandler import log
import nvwave
import speech
import synthDriverHandler
import ui
import wx

from synthDrivers._mossTtsNano import catalog, engine, model_dirs, playback, voices
from synthDrivers._mossTtsNano.languages import SAMPLES, sample_for, supported_language

addonHandler.initTranslation()

_SYNTH = "moss_tts_nano"
_AUDIO_WILDCARD = _("Reference audio (*.wav;*.mp3;*.flac)|*.wav;*.mp3;*.flac")


@dataclass(frozen=True)
class Entry:
	voice: voices.Voice | None
	reference: catalog.Reference | None

	@property
	def key(self):
		return self.voice.key if self.voice else self.reference.key

	@property
	def name(self):
		return self.voice.name if self.voice else self.reference.name

	@property
	def language(self):
		return self.voice.language if self.voice else self.reference.language


def _language_name(code):
	return (languageHandler.getLanguageDescription(code) or code) if code else _("Unspecified")


def _moss():
	synth = synthDriverHandler.getSynth()
	return synth if synth and synth.name == _SYNTH else None


class VoiceManager(wx.Dialog):
	def __init__(self, parent):
		super().__init__(parent, title=_("MOSS-TTS-Nano settings and voices"), style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
		self._models = model_dirs()
		self._references = catalog.cached_references()
		self._entries = []
		self._closed = False
		self._busy = False
		self._refreshing = False
		self._preview = None
		synth = _moss()

		languages = sorted(SAMPLES, key=lambda code: _language_name(code).casefold())
		self._languages = ["", *languages]
		sizer = wx.BoxSizer(wx.VERTICAL)
		self._language = self._choice(
			sizer, _("Language for &NVDA and previews"),
			[_("Automatic (from text)"), *map(_language_name, languages)],
		)
		self._language.SetSelection(self._languages.index(synth.language) if synth and synth.language in self._languages else 0)
		self._language.Bind(wx.EVT_CHOICE, self._on_language)
		self._buffer = self._choice(
			sizer, _("Playback &buffer"), [_("Automatic"), _("Fast response"), _("Smooth playback")]
		)
		self._buffer.SetSelection(playback.MODES.index(synth.buffer) if synth else 0)

		sizer.Add(wx.StaticText(self, label=_("V&oices")), flag=wx.LEFT | wx.RIGHT | wx.TOP, border=10)
		self._list = wx.ListCtrl(self, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
		self._list.SetName(_("Voices"))
		for index, (title, width) in enumerate((
			(_("Voice"), 240), (_("Reference language"), 165), (_("Availability"), 165),
		)):
			self._list.InsertColumn(index, title, width=width)
		self._list.SetMinSize((590, 235))
		self._list.Bind(wx.EVT_LIST_ITEM_SELECTED, self._on_selection)
		self._list.Bind(wx.EVT_LIST_ITEM_DESELECTED, self._on_selection)
		sizer.Add(self._list, proportion=1, flag=wx.EXPAND | wx.ALL, border=10)

		actions = wx.BoxSizer(wx.HORIZONTAL)
		self._preview_button = self._button(actions, _("&Preview"), self._on_preview)
		self._use = self._button(actions, _("&Use in NVDA"), self._on_use)
		self._download = self._button(actions, _("&Download and install"), self._on_download)
		self._download_all = self._button(actions, _("Download a&ll"), self._on_download_all)
		sizer.Add(actions, flag=wx.LEFT | wx.RIGHT, border=10)

		library = wx.BoxSizer(wx.HORIZONTAL)
		self._add = self._button(library, _("&Add voice..."), self._on_add)
		self._remove = self._button(library, _("&Remove voice"), self._on_remove)
		self._refresh = self._button(library, _("Re&fresh list"), lambda event: self._refresh_list(force=True))
		sizer.Add(library, flag=wx.LEFT | wx.RIGHT | wx.TOP, border=10)

		self._status = wx.StaticText(self, label=" ")
		sizer.Add(self._status, flag=wx.EXPAND | wx.ALL, border=10)
		close = wx.Button(self, id=wx.ID_CANCEL, label=_("&Close"))
		sizer.Add(close, flag=wx.ALIGN_RIGHT | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=10)
		self.Bind(wx.EVT_BUTTON, self._on_close, close)
		self.Bind(wx.EVT_CLOSE, self._on_close)
		self.SetSizerAndFit(sizer)
		self.SetMinSize(self.GetSize())
		self._populate(synth.voice if synth else voices.DEFAULT_PRESET)
		self._list.SetFocus()
		if self._models:
			engine.prepare(self._models)
		wx.CallAfter(self._refresh_list)

	def _choice(self, sizer, label, options):
		row = wx.BoxSizer(wx.HORIZONTAL)
		row.Add(wx.StaticText(self, label=label), flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=8)
		choice = wx.Choice(self, choices=options)
		choice.SetName(label.replace("&", ""))
		row.Add(choice, proportion=1, flag=wx.EXPAND)
		sizer.Add(row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, border=10)
		return choice

	def _button(self, row, label, action):
		button = wx.Button(self, label=label)
		button.Bind(wx.EVT_BUTTON, action)
		row.Add(button, flag=wx.RIGHT, border=8)
		return button

	def _selected(self):
		index = self._list.GetFirstSelected()
		return self._entries[index] if 0 <= index < len(self._entries) else None

	def _chosen_language(self):
		return self._languages[self._language.GetSelection()]

	def _populate(self, selected=None):
		if selected is None and (current := self._selected()):
			selected = current.key
		installed = voices.installed(self._models)
		entries = [
			Entry(voice, self._references.get(voice.reference))
			for voice in installed.values()
		]
		known = {entry.voice.reference for entry in entries if entry.voice.reference}
		entries.extend(Entry(None, ref) for ref in self._references.values() if ref.filename not in known)
		language = self._chosen_language()
		self._entries = sorted(entries, key=lambda entry: (bool(language and entry.language != language), entry.name.casefold()))
		self._list.Freeze()
		try:
			self._list.DeleteAllItems()
			selection = 0
			for index, entry in enumerate(self._entries):
				self._list.InsertItem(index, entry.name)
				self._list.SetItem(index, 1, _language_name(entry.language))
				if not entry.voice:
					availability = _("Available to download")
				elif entry.voice.preset:
					availability = _("Built in")
				else:
					availability = _("Installed")
				self._list.SetItem(index, 2, availability)
				if entry.key == selected:
					selection = index
			if self._entries:
				self._list.Select(selection)
				self._list.EnsureVisible(selection)
		finally:
			self._list.Thaw()
		self._update_buttons()

	def _update_buttons(self):
		entry = self._selected()
		self._preview_button.SetLabel(_("&Stop preview") if self._preview else _("&Preview"))
		self._preview_button.Enable(bool(self._preview or entry and self._models))
		self._use.Enable(bool(entry and entry.voice and self._models))
		local = entry and entry.voice
		self._download.SetLabel(_("Save reference &audio...") if local else _("&Download and install"))
		self._download.Enable(bool(entry and entry.reference and not self._busy))
		self._download_all.Enable(not self._busy and any(not item.voice for item in self._entries))
		self._add.Enable(not self._busy)
		self._remove.Enable(bool(local and local.audio and not self._busy))
		self._refresh.Enable(not self._refreshing)

	def _set_status(self, message, *, announce=False):
		self._status.SetLabel(message)
		self.Layout()
		if announce:
			ui.message(message)

	def _on_selection(self, event):
		self._update_buttons()

	def _on_language(self, event):
		self._stop_preview()
		self._populate()

	def _refresh_list(self, *, force=False):
		if self._closed or self._refreshing:
			return
		self._refreshing = True
		self._update_buttons()

		def refresh():
			try:
				references, errors = catalog.refresh(force=force)
			except Exception:
				log.warning("Could not refresh the MOSS-TTS-Nano voice catalog", exc_info=True)
				references, errors = catalog.cached_references(), catalog.SOURCES
			wx.CallAfter(self._catalog_ready, references, errors, force)

		threading.Thread(target=refresh, name="mossTtsNanoCatalog", daemon=True).start()

	def _catalog_ready(self, references, errors, announce):
		if self._closed:
			return
		self._refreshing = False
		self._references = references
		self._populate()
		if not self._busy and self._preview is None:
			status = _("Showing saved entries for unavailable online sources.") if errors else _("Voice list is up to date.")
			self._set_status(status, announce=announce)

	def _task(self, message, action, complete):
		if self._busy:
			return
		self._busy = True
		self._update_buttons()
		self._set_status(message)

		def run():
			try:
				result = action()
			except Exception as error:
				log.warning("MOSS-TTS-Nano voice operation failed", exc_info=True)
				wx.CallAfter(self._task_done, complete, None, str(error))
			else:
				wx.CallAfter(self._task_done, complete, result, None)

		threading.Thread(target=run, name="mossTtsNanoVoice", daemon=True).start()

	def _task_done(self, complete, result, error):
		if self._closed:
			return
		self._busy = False
		self._update_buttons()
		if error:
			self._set_status(_("Voice operation failed. {error}").format(error=error), announce=True)
		else:
			complete(result)

	def _installed(self, key):
		self._populate(key)
		self._set_status(_("Voice installed."), announce=True)

	def _on_add(self, event):
		menu = wx.Menu()
		try:
			for label, action in (
				(_("Clone from a &recording..."), lambda event: self._import(clone=True)),
				(_("Install a local &voice file..."), lambda event: self._import(clone=False)),
				(_("Install from a &web address..."), self._from_url),
			):
				item = menu.Append(wx.ID_ANY, label)
				menu.Bind(wx.EVT_MENU, action, item)
			self._add.PopupMenu(menu)
		finally:
			menu.Destroy()

	def _ask_name(self, default):
		with wx.TextEntryDialog(self, _("Voice name"), _("Install voice"), default) as dialog:
			if dialog.ShowModal() == wx.ID_OK:
				return dialog.GetValue().strip()
		return None

	def _import(self, *, clone):
		wildcard = _AUDIO_WILDCARD if clone else _("Voice files (*.wav;*.mp3;*.flac;*.zip)|*.wav;*.mp3;*.flac;*.zip")
		with wx.FileDialog(self, message=_("Choose a voice file"), wildcard=wildcard, style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST) as dialog:
			if dialog.ShowModal() != wx.ID_OK:
				return
			path = Path(dialog.GetPath())
		name = "" if path.suffix.lower() == ".zip" else self._ask_name(path.stem)
		if name is not None:
			self._task(_("Installing voice..."), lambda: voices.import_file(path, name, None), self._installed)

	def _from_url(self, event):
		with wx.TextEntryDialog(self, _("HTTPS address of a WAV, MP3 or FLAC reference"), _("Install from a web address")) as dialog:
			if dialog.ShowModal() != wx.ID_OK:
				return
			url = dialog.GetValue().strip()
		name = self._ask_name("")
		if not name:
			return

		def install():
			with catalog.temporary_audio(url) as path:
				return voices.install_audio(path, name, None)

		self._task(_("Downloading voice..."), install, self._installed)

	def _on_download(self, event):
		entry = self._selected()
		if not entry or not entry.reference:
			return
		reference = entry.reference
		if not entry.voice:
			self._task(_("Downloading voice..."), lambda: catalog.install_reference(reference), self._installed)
			return
		def download():
			with catalog.temporary_audio(reference.url, reference.digest) as path:
				return path.read_bytes(), path.suffix

		def save(result):
			data, suffix = result
			filename = Path(reference.filename).with_suffix(suffix).name
			with wx.FileDialog(
				self, message=_("Save reference audio"), defaultFile=filename, wildcard=f"*{suffix}|*{suffix}",
				style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
			) as dialog:
				if dialog.ShowModal() != wx.ID_OK:
					return
				target = Path(dialog.GetPath())
			self._task(_("Saving reference audio..."), lambda: target.write_bytes(data),
				lambda _: self._set_status(_("Reference audio saved."), announce=True))

		self._task(_("Downloading voice..."), download, save)

	def _on_download_all(self, event):
		references = [entry.reference for entry in self._entries if not entry.voice]

		def install():
			count = 0
			for reference in references:
				try:
					catalog.install_reference(reference)
					count += 1
				except (OSError, ValueError):
					log.warning("Could not install OpenMOSS reference %s", reference.filename, exc_info=True)
			return count

		def done(count):
			self._populate()
			self._set_status(
				_("Installed {count} of {total} available voices.").format(count=count, total=len(references)),
				announce=True,
			)

		self._task(_("Downloading available voices..."), install, done)

	def _on_remove(self, event):
		entry = self._selected()
		if not entry or not entry.voice or not entry.voice.audio:
			return
		if wx.MessageBox(
			_("Remove {name} from the voice list?").format(name=entry.name),
			_("Remove voice"), wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION, self
		) != wx.YES:
			return
		self._stop_preview()

		def done(_):
			if (synth := _moss()) and synth.voice == entry.key:
				speech.cancelSpeech()
				synthDriverHandler.changeVoice(synth, voices.DEFAULT_PRESET)
				synth.saveSettings()
			self._populate()
			self._set_status(_("Voice removed."), announce=True)

		self._task(_("Removing voice..."), lambda: voices.remove_voice(entry.key), done)

	def _on_use(self, event):
		entry = self._selected()
		if not entry or not entry.voice:
			return
		self._stop_preview()
		if not _moss() and not synthDriverHandler.setSynth(_SYNTH):
			self._set_status(_("NVDA could not activate MOSS-TTS-Nano."), announce=True)
			return
		synth = _moss()
		speech.cancelSpeech()
		synth.language = self._chosen_language()
		synth.buffer = playback.MODES[self._buffer.GetSelection()]
		synthDriverHandler.changeVoice(synth, entry.key)
		synth.saveSettings()
		self._set_status(_("Using {voice} in NVDA.").format(voice=entry.name), announce=True)

	def _on_preview(self, event):
		if self._preview:
			self._stop_preview()
			self._set_status(_("Preview stopped."))
			return
		entry = self._selected()
		if not entry or not self._models:
			return
		speech.cancelSpeech()
		cancel = threading.Event()
		player = nvwave.WavePlayer(
			channels=1, samplesPerSec=engine.SAMPLE_RATE, bitsPerSample=8 * engine.FRAME_BYTES,
			outputDevice=config.conf["audio"]["outputDevice"],
		)
		self._preview = (cancel, player)
		locale = self._chosen_language() or supported_language(languageHandler.getLanguage()) or entry.language
		text = sample_for(locale)
		self._update_buttons()
		self._set_status(_("Preparing preview..."))

		def preview():
			error = None
			try:
				source = nullcontext(None) if entry.voice else catalog.temporary_audio(entry.reference.url, entry.reference.digest)
				with source as path:
					voice = entry.voice or voices.Voice(entry.key, entry.name, entry.language, audio=path)
					pcm = b"".join(engine.speech_chunks(engine.prepare(self._models), text, voice, (50, 50, 100), cancel))
				if not cancel.is_set():
					if not pcm:
						raise RuntimeError(_("The model returned no audio."))
					player.feed(pcm)
					if not cancel.is_set():
						player.idle()
			except Exception as exc:
				error = str(exc)
				log.warning("MOSS-TTS-Nano preview failed", exc_info=True)
			finally:
				try:
					player.close()
				finally:
					wx.CallAfter(self._preview_done, cancel, error)

		threading.Thread(target=preview, name="mossTtsNanoPreview", daemon=True).start()

	def _preview_done(self, cancel, error):
		if not self._closed and self._preview and self._preview[0] is cancel:
			self._preview = None
			self._update_buttons()
			if error:
				self._set_status(_("Preview failed. {error}").format(error=error), announce=True)
			else:
				self._set_status(_("Preview stopped.") if cancel.is_set() else _("Preview finished."))

	def _stop_preview(self):
		if self._preview:
			cancel, player = self._preview
			self._preview = None
			engine.stop(cancel)
			player.stop()
		self._update_buttons()

	def _on_close(self, event):
		self._closed = True
		self._stop_preview()
		if self.IsModal():
			self.EndModal(wx.ID_CANCEL)
		else:
			self.Destroy()
