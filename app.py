from flask import Flask, render_template, request
from transformers import pipeline
from textblob import TextBlob
import langdetect
import pycountry

app = Flask(__name__)

# Load the model once at startup
print("Loading Hugging Face model... This may take a while.")
try:
    sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    sentiment_analyzer = None

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        text = request.form.get('text', '').strip()
        if not text:
            return render_template('index.html', error="Please enter some text to analyze.")

        # Sentiment Analysis
        sentiment_label = "N/A"
        sentiment_score = 0.0
        if sentiment_analyzer:
            try:
                res = sentiment_analyzer(text)[0]
                sentiment_label = res['label'].capitalize()
                sentiment_score = round(res['score'], 2)
            except Exception as e:
                print(f"Sentiment analysis error: {e}")

        # Autocorrect
        corrected_text = text
        try:
            blob = TextBlob(text)
            corrected_text = str(blob.correct())
        except Exception as e:
            print(f"Autocorrect error: {e}")

        # Language Detection
        lang_name = "Unknown"
        lang_code = "xx"
        try:
            lang_code = langdetect.detect(text)
            language = pycountry.languages.get(alpha_2=lang_code)
            if language:
                lang_name = language.name
            else:
                language_alpha3 = pycountry.languages.get(alpha_3=lang_code)
                if language_alpha3:
                    lang_name = language_alpha3.name
                else:
                    lang_name = lang_code.upper()
        except langdetect.lang_detect_exception.LangDetectException:
            pass

        return render_template('index.html', 
                               text=text,
                               sentiment=sentiment_label, 
                               confidence=sentiment_score,
                               autocorrect=corrected_text,
                               lang_name=lang_name,
                               lang_code=lang_code)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
