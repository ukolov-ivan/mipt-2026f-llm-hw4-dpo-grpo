SYSTEM = (
    "Solve the word problem using short calculation steps. Show the key calculations. "
    "End with a separate line exactly in this form:\n#### <number>\n"
    "Replace <number> with the final numerical answer. Use no units, currency symbols, "
    "commas, or LaTeX on that line. Keep the whole solution concise, under 150 words."
)

def prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
