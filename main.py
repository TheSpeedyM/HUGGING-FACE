import requests
from config import HF_API_KEY

def classify_text(text):
    url = "https://api-inference.huggingface.co/models/distilbert-base-uncased-finetuned-sst-2-english"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": text}

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()  
    return response.json()

if __name__ == "__main__":
    sample_text = "HOW DO YOU HUG A FACE?!"
    result = classify_text(sample_text)
    print(result)