"""Analyze emotions with IBM Watson NLP."""
import requests


def emotion_detector(text_to_analyze):
    """Return five emotion scores and the highest-scoring emotion."""
    emotions = ("anger", "disgust", "fear", "joy", "sadness")
    if not text_to_analyze or not text_to_analyze.strip():
        return dict.fromkeys((*emotions, "dominant_emotion"))
    response = requests.post(
        "https://sn-watson-emotion.labs.skills.network/v1/"
        "watson.runtime.nlp.v1/NlpService/EmotionPredict",
        json={"raw_document": {"text": text_to_analyze}},
        headers={
            "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
        },
        timeout=20,
    )
    if response.status_code == 400:
        return dict.fromkeys((*emotions, "dominant_emotion"))
    response.raise_for_status()
    prediction = response.json()["emotionPredictions"][0]["emotion"]
    scores = {emotion: prediction[emotion] for emotion in emotions}
    return {**scores, "dominant_emotion": max(scores, key=scores.__getitem__)}
