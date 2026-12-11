import gradio as gr
from transformers import AutoTokenizer, T5ForConditionalGeneration

REPO = "MHkhan50/roman-urdu-byt5-small-spelling-normaliser"
tok = AutoTokenizer.from_pretrained(REPO)
model = T5ForConditionalGeneration.from_pretrained(REPO).eval()


def normalise(words, lexicon_text, beams=8):
    lexicon = {w.strip().lower() for w in lexicon_text.replace(",", "\n").split("\n") if w.strip()}
    rows = []
    for word in [w.strip().lower() for w in words.split() if w.strip()][:30]:
        x = tok([word], return_tensors="pt")
        out = model.generate(**x, num_beams=beams, num_return_sequences=beams, max_new_tokens=40)
        cands = list(dict.fromkeys(c.strip() for c in tok.batch_decode(out, skip_special_tokens=True)))
        pick = next((c for c in cands if c in lexicon), None) if lexicon else None
        rows.append([word, pick or cands[0], "lexicon" if pick else "model's top guess", ", ".join(cands[:5])])
    return rows


with gr.Blocks(title="Roman Urdu spelling normaliser") as demo:
    gr.Markdown(
        "# Roman Urdu spelling normaliser\n"
        "Maps variant spellings (*khushee*, *zindgi*) to a common form with a fine-tuned ByT5-small model. "
        "Add your own list of accepted spellings: on unseen words the model with a lexicon was right 81-84% of the time, "
        "its raw first guess only about 34%. [Model card](https://huggingface.co/" + REPO + ")")
    words = gr.Textbox(label="Words to normalise (space-separated, up to 30)", value="khushee zindgi muhabat")
    lex = gr.Textbox(label="Accepted spellings (optional, one per line or comma-separated)",
                     value="khushi, zindagi, mohabbat", lines=3)
    btn = gr.Button("Normalise", variant="primary")
    table = gr.Dataframe(headers=["Input", "Output", "Chosen from", "Top 5 candidates"], wrap=True)
    btn.click(normalise, [words, lex], table)

demo.launch()
