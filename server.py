"""Serve the Watson emotion detector through Flask."""
from flask import Flask, render_template, request
from requests import RequestException

from EmotionDetection import emotion_detector

app = Flask(__name__)


@app.get("/")
def index():
    """Render the course starter interface."""
    return render_template("index.html")


@app.get("/emotionDetector")
def detect_emotion():
    """Return the emotion scores as a user-facing sentence."""
    try:
        scores = emotion_detector(request.args.get("textToAnalyze", ""))
    except RequestException:
        return "The emotion detection service is unavailable. Please try again.", 502
    if scores["dominant_emotion"] is None:
        return "Invalid text! Please try again!"
    return (
        f"For the given statement, the system response is 'anger': {scores['anger']}, "
        f"'disgust': {scores['disgust']}, 'fear': {scores['fear']}, "
        f"'joy': {scores['joy']} and 'sadness': {scores['sadness']}. "
        f"The dominant emotion is {scores['dominant_emotion']}."
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
