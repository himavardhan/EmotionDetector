import json
from urllib import error
from urllib import request
from flask import Flask, Response, jsonify, render_template, request

ENDPOINT = "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
MODEL_ID = "emotion_aggregated-workflow_lang_en_stock"

app = Flask(__name__)

def emotion_detector(text: str) -> dict:
    payload = json.dumps({"raw_document": {"text": text}}).encode("utf-8")
    req = request.Request(
        ENDPOINT,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "grpc-metadata-mm-model-id": MODEL_ID,
        },
    )
    try:
        with request.urlopen(req, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.URLError as exc:
        raise RuntimeError(
            "Failed to reach Watson endpoint. Check internet/DNS or endpoint URL."
        ) from exc


@app.get("/")
def index():
    return render_template('emotion_detector.html')


@app.post("/emotion")
def emotion() -> tuple[Response, int] | Response:
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()

    # Also allow plain HTML form posts: <textarea name="text">...</textarea>
    if not text:
        text = request.form.get("emotiontext", "").strip()

    if not text:
        return jsonify({"error": "Provide a non-empty 'text' in JSON or form body."}), 400

    try:
        # return jsonify({"message": text})
        return jsonify(emotion_detector(text))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 502


def main() -> None:
    app.run(host="127.0.0.1", port=5000, debug=True)


if __name__ == "__main__":
    main()