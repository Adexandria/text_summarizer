import spaces  # keep this before torch
import gradio as gr

from api.predict import qwen_inference, t5_inference

qwen_inference.load_model()
t5_inference.load_model("t5-v1")
t5_inference.load_model("t5-v2")


@spaces.GPU
def summarize(text, model):
    if not text.strip():
        raise gr.Error("Please enter some text to summarize.")
    if model == "qwen":
        return qwen_inference.predict(text)
    return t5_inference.predict(model, text)


theme = gr.themes.Soft(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
)

css = """
.gradio-container { max-width: 1000px !important; margin: auto !important; }
#header { text-align: center; padding: 16px 0; }
"""

with gr.Blocks(title="Text Summarizer") as demo:
    gr.Markdown(
        "# Text Summarizer\n"
        "Turn instructions into a short, imperative summary.",
        elem_id="header",
    )

    with gr.Row(equal_height=True):
        with gr.Column():
            text = gr.Textbox(
                label="Your text",
                placeholder="Paste your instructions here...",
                lines=12,
            )
            model = gr.Radio(
                choices=[
                    ("T5 v1", "t5-v1"),
                    ("T5 v2", "t5-v2"),
                    ("Qwen QLoRA", "qwen"),
                ],
                value="t5-v2",
                label="Model",
            )
            with gr.Row():
                clear = gr.Button("Clear", variant="secondary")
                submit = gr.Button("Summarize", variant="primary")

        with gr.Column():
            output = gr.Textbox(
                label="Summary",
                lines=12,
                interactive=False,
                buttons=["copy"],
            )

    gr.Examples(
        examples=[[
            "Whisk flour, eggs and milk until smooth. Heat a greased pan, "
            "pour in some batter and cook until golden on both sides.",
            "t5-v2",
        ]],
        inputs=[text, model],
    )

    submit.click(summarize, [text, model], output, api_name="summarize")
    clear.click(lambda: ("", ""), outputs=[text, output], api_visibility="private")

demo.launch(theme=theme, css=css)