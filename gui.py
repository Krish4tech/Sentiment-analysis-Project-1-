import sys
import joblib
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton

model_path = "D:/Sentiment Analysis/models/sentiment_model.pkl"
vectorizer_path = "D:/Sentiment Analysis/models/tfidf_vectorizer.pkl"

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

class SentimentApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sentiment Analysis")
        self.setGeometry(100, 100, 400, 200)
        layout = QVBoxLayout()
        self.label = QLabel("Enter text:")
        self.textbox = QLineEdit(self)
        self.button = QPushButton("Analyze Sentiment", self)
        self.button.clicked.connect(self.predict_sentiment)
        self.result_label = QLabel("Sentiment: ")
        layout.addWidget(self.label)
        layout.addWidget(self.textbox)
        layout.addWidget(self.button)
        layout.addWidget(self.result_label)
        self.setLayout(layout)
    def predict_sentiment(self):
        text = self.textbox.text()
        if text.strip() == "":
            self.result_label.setText("Sentiment: Please enter some text!")
            return
        text_tfidf = vectorizer.transform([text])
        sentiment = model.predict(text_tfidf)[0]
        self.result_label.setText(f"Sentiment: {sentiment}")
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SentimentApp()
    window.show()
    sys.exit(app.exec_())
