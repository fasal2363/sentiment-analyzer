import dotenv as de
import os
from transformers import pipeline
from openai import OpenAI

de.load_dotenv()

class Analyser:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
        self.msgs = [{
            'role' : 'system',
            'content' : 'classify the sentiment of the text as postive, negative or neutral'
        }]

    def sentiment_analysis(self, text):
        label = ['finance', 'health', 'sports']
        result = self.classifier(text, candidate_labels = label)

        return result 
    

    def chat(self):
        while True:
            user_input = input('express your thought( exit to stop)').strip()
            if user_input.lower() == 'exit':
                break

            result = self.sentiment_analysis(user_input)
            print('sentiment : ', result)

def main():
    analyzer = Analyser()
    analyzer.chat()
    print('by')

if __name__ == '__main__' :
    main()