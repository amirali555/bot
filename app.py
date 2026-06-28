import os, uuid, wave, struct, tempfile, subprocess
from flask import Flask, request, jsonify, send_file
from openai import OpenAI
import whisper
from gtts import gTTS

app = Flask(__name__)

GAPGPT_API_KEY = "sk-..."  # ← کلید خودت رو جایگزین کن
chat_client = OpenAI(api_key=GAPGPT_API_KEY, base_url="https://api.gapgpt.app/v1")
MODEL_CHAT = "gapgpt-qwen-3.5"

whisper_model = whisper.load_model("tiny")
os.makedirs("received_audio", exist_ok=True)
os.makedirs("response_audio", exist_ok=True)

def wav_8bit_to_pcm16(wav_path, gain_db=9.0):
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 1
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    offset = int(sum(raw) / len(raw))
    gain = 10 ** (gain_db / 20.0)
    samples = []
    for b in raw:
        s = (b - offset) * 256 * gain
        s = max(min(int(s), 32767), -32768)
        samples.append(s)
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    return pcm, framerate

def text_to_wav_gtts(text, output_wav):
    try:
        mp3_temp = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.mp3")
        tts = gTTS(text=text, lang='fa', slow=False)
        tts.save(mp3_temp)
        subprocess.run([
            "ffmpeg", "-y", "-i", mp3_temp,
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            output_wav
        ], check=True, capture_output=True)
        os.remove(mp3_temp)
        return True
    except Exception as e:
        print(f"gTTS error: {e}")
        return False

@app.route('/upload', methods=['POST'])
def upload():
    if request.content_type != 'audio/wav':
        return jsonify({"error": "wav required"}), 400
    in_file = f"received_{uuid.uuid4().hex}.wav"
    in_path = os.path.join("received_audio", in_file)
    with open(in_path, "wb") as f:
        f.write(request.data)
    try:
        pcm_16, rate = wav_8bit_to_pcm16(in_path)
        temp_wav = os.path.join(tempfile.gettempdir(), f"conv_{uuid.uuid4().hex}.wav")
        with wave.open(temp_wav, "w") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
            wf.writeframes(pcm_16)
        result = whisper_model.transcribe(temp_wav, language="fa")
        os.remove(temp_wav)
        user_text = result["text"].strip()
        if not user_text:
            return jsonify({"text": "متوجه نشدم", "audio_url": ""})
        resp = chat_client.chat.completions.create(
            model=MODEL_CHAT,
            messages=[
                {"role": "system", "content": "دستیار فارسی‌زبان مفید."},
                {"role": "user", "content": user_text}
            ],
            temperature=0.7,
            max_tokens=300
        )
        answer = resp.choices[0].message.content.strip()
        out_file = f"resp_{uuid.uuid4().hex}.wav"
        out_path = os.path.join("response_audio", out_file)
        audio_url = ""
        if text_to_wav_gtts(answer, out_path):
            audio_url = f"/audio/{out_file}"
        return jsonify({"text": answer, "audio_url": audio_url})
    except Exception as e:
        return jsonify({"text": f"خطا: {str(e)}", "audio_url": ""}), 500

@app.route('/audio/<filename>')
def get_audio(filename):
    return send_file(os.path.join("response_audio", filename), mimetype='audio/wav')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
