// static/js/voice.js

let recognizer;

export function speak(text) {
  if (!('speechSynthesis' in window)) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = 'en-GB';
  utter.rate = 1.0;
  utter.pitch = 1.0;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utter);
}

function initSpeech() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) return null;
  const rec = new SR();
  rec.lang = 'en-GB';
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  return rec;
}

export function attachMic(inputId, onTextReady) {
  const btn = document.getElementById('micBtn');
  const input = document.getElementById(inputId);
  if (!btn || !input) return;

  btn.addEventListener('click', () => {
    if (!recognizer) recognizer = initSpeech();
    if (!recognizer) {
      alert('Speech recognition not supported in this browser.');
      return;
    }
    recognizer.onresult = (e) => {
      const text = e.results[0][0].transcript;
      input.value = text;
      onTextReady(text);
    };
    recognizer.start();
  });
}
