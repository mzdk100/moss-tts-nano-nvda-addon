"""Sample prompts for the languages enumerated by the OpenMOSS Nano model card."""

SAMPLES = {
	"ar": "مرحبًا. هذه عينة من الصوت المحدد.",
	"cs": "Dobrý den. Toto je ukázka vybraného hlasu.",
	"da": "Hej. Dette er en prøve på den valgte stemme.",
	"de": "Hallo. So klingt die ausgewählte Stimme.",
	"el": "Γεια σας. Αυτό είναι ένα δείγμα της επιλεγμένης φωνής.",
	"en": "Hello. This is a sample of the selected voice.",
	"es": "Hola. Esta es una muestra de la voz seleccionada.",
	"fa": "سلام. این نمونه‌ای از صدای انتخاب‌شده است.",
	"fr": "Bonjour. Voici un exemple de la voix sélectionnée.",
	"hu": "Üdvözlöm. Így hangzik a kiválasztott hang.",
	"it": "Ciao. Questo è un esempio della voce selezionata.",
	"ja": "こんにちは。選んだ音声のサンプルです。",
	"ko": "안녕하세요. 선택한 음성의 예시입니다.",
	"pl": "Dzień dobry. To próbka wybranego głosu.",
	"pt": "Olá. Esta é uma amostra da voz selecionada.",
	"ru": "Здравствуйте. Это пример выбранного голоса.",
	"sv": "Hej. Så här låter den valda rösten.",
	"tr": "Merhaba. Bu, seçilen sesin bir örneğidir.",
	"zh": "您好，这是所选语音的试听示例。",
}


def supported_language(code):
	if not isinstance(code, str):
		return None
	root = code.lower().replace("-", "_").split("_", 1)[0]
	if root == "jp":
		root = "ja"
	return root if root in SAMPLES else None


def sample_for(code):
	return SAMPLES.get(supported_language(code), SAMPLES["en"])
