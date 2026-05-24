#@title Imports
import gradio as gr
from transformers import pipeline

#@title Loading Models

sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

zero_shot_pipe = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# Default topic labels users can customise
DEFAULT_TOPICS = "technology, education, health, politics, sports, entertainment, business, science"
