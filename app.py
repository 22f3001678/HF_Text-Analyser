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

#@title Core Functions

def analyze_sentiment(text: str):
    """Run sentiment analysis on a single piece of text."""
    if not text.strip():
        return "Please enter some text.", None

    result = sentiment_pipe(text[:512])[0]   # capping @ 512 tokens
    label = result["label"]
    score = result["score"]

    emoji = ":-D POSITIVE" if label == "POSITIVE" else ":-( NEGATIVE"
    bar = "|" * int(score * 20) + "--" * (20 - int(score * 20))

    output = (
        f"**Sentiment:** {emoji}\n\n"
        f"**Confidence:** {score:.1%}\n\n"
        f"`[{bar}]`"
    )
    return output


def classify_topics(text: str, topics_str: str):
    """Zero-shot classify text against user-defined topic labels."""
    if not text.strip():
        return "Please enter some text.", None

    labels = [t.strip() for t in topics_str.split(",") if t.strip()]
    if len(labels) < 2:
        return "Please provide at least 2 comma-separated topics.", None

    result = zero_shot_pipe(text[:512], candidate_labels=labels)

    lines = ["**Topic scores:**\n"]
    for label, score in zip(result["labels"], result["scores"]):
        bar = "|" * int(score * 20) + "--" * (20 - int(score * 20))
        lines.append(f"**{label.capitalize()}** {score:.1%}  `[{bar}]`")

    return "\n".join(lines)


def analyze_batch(texts_raw: str):
    """Sentiment analysis on multiple lines of text."""
    lines = [l.strip() for l in texts_raw.strip().split("\n") if l.strip()]
    if not lines:
        return "Enter one sentence per line."

    rows = []
    for line in lines[:10]:   # cap at 10 to keep it snappy
        result = sentiment_pipe(line[:512])[0]
        emoji = ":D" if result["label"] == "POSITIVE" else ":("
        rows.append(f"{emoji} **{result['score']:.1%}** — {line}")

    return "\n\n".join(rows)

#@title UI

css = """
body { font-family: 'Georgia', serif; }
.gradio-container { max-width: 820px !important; margin: auto; }
h1 { text-align: center; font-size: 2rem; margin-bottom: 0.25rem; }
.subtitle { text-align: center; color: #666; margin-bottom: 1.5rem; font-style: italic; }
footer { display: none !important; }
"""

with gr.Blocks(css=css, title="Smart Text Analyst") as demo:
    gr.HTML("<h1>Smart Text Analyst</h1>")
    gr.HTML("<p class='subtitle'>Powered by DistilBERT & BART · Runs entirely on CPU</p>")

    with gr.Tabs():

      # Sentiment
        with gr.TabItem("Sentiment Analysis"):
            gr.Markdown("Classify a piece of text as **positive** or **negative** with a confidence score.")
            with gr.Row():
                with gr.Column():
                    sentiment_input = gr.Textbox(
                        lines=4,
                        placeholder="Type or paste text here…",
                        label="Your Text"
                    )
                    sentiment_btn = gr.Button("Analyse Sentiment", variant="primary")
                with gr.Column():
                    sentiment_output = gr.Markdown(label="Result")

            sentiment_btn.click(
                fn=analyze_sentiment,
                inputs=sentiment_input,
                outputs=sentiment_output
            )

            gr.Examples(
                examples=[
                    ["I absolutely loved the workshop — incredibly well organised!"],
                    ["The instructions were confusing and the support was unhelpful."],
                    ["The movie was not bad at all, I quite enjoyed it."],
                ],
                inputs=sentiment_input,
            )

        # Topic Classification
        with gr.TabItem("Topic Classification"):
            gr.Markdown("Detect which topic a piece of text is about — **no training needed**. Edit the topic list to fit your use case.")
            with gr.Row():
                with gr.Column():
                    topic_input = gr.Textbox(
                        lines=4,
                        placeholder="Type or paste text here…",
                        label="Your Text"
                    )
                    topic_labels = gr.Textbox(
                        value=DEFAULT_TOPICS,
                        label="Topics (comma-separated)",
                        lines=2
                    )
                    topic_btn = gr.Button("Classify Topic", variant="primary")
                with gr.Column():
                    topic_output = gr.Markdown(label="Result")

            topic_btn.click(
                fn=classify_topics,
                inputs=[topic_input, topic_labels],
                outputs=topic_output
            )

            gr.Examples(
                examples=[
                    ["Scientists have discovered a new exoplanet that may harbour liquid water.", DEFAULT_TOPICS],
                    ["The central bank raised interest rates for the third consecutive quarter.", DEFAULT_TOPICS],
                    ["The patient was prescribed a new immunotherapy treatment.", DEFAULT_TOPICS],
                ],
                inputs=[topic_input, topic_labels],
            )

        # Batch Feedback
        with gr.TabItem("Batch Feedback Analyser"):
            gr.Markdown(
                "Paste multiple lines of feedback (one per line) and get a sentiment score for each. "
                "Great for **survey responses, reviews, or student feedback** — exactly like the dataset in the notebooks!"
            )
            batch_input = gr.Textbox(
                lines=8,
                placeholder="The course content was very well structured.\nThe lectures were too fast.\nI really enjoyed the practical sessions.",
                label="Feedback Lines (one per line, max 10)"
            )
            batch_btn = gr.Button("Analyse All", variant="primary")
            batch_output = gr.Markdown(label="Results")

            batch_btn.click(
                fn=analyze_batch,
                inputs=batch_input,
                outputs=batch_output
            )

            gr.Examples(
                examples=[[
                    "The course content was very well structured and informative.\n"
                    "The lectures were too fast and difficult to understand.\n"
                    "I really enjoyed the practical sessions and assignments.\n"
                    "The instructor did not explain concepts clearly.\n"
                    "Overall the course was excellent and very helpful.\n"
                    "The workload was heavy and deadlines were stressful."
                ]],
                inputs=batch_input,
            )

    gr.HTML("<p style='text-align:center;color:#aaa;font-size:0.8rem;margin-top:1rem;'>"
            "Models: distilbert-base-uncased-finetuned-sst-2-english · facebook/bart-large-mnli</p>")

demo.launch()