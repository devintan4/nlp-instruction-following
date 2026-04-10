import os
import time

import torch
from flask import Flask, jsonify, render_template_string, request
from transformers import AutoModelForCausalLM, AutoTokenizer


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.getenv("MODEL_DIR", BASE_DIR)
MODEL_FILE = os.path.join(MODEL_DIR, "model.safetensors")
DEFAULT_SYSTEM_PROMPT = (
    "You are MedAI Assistant. Provide educational medical information clearly and safely. "
    "Do not claim to replace a doctor."
)


PAGE_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MedAI Assistant</title>
  <style>
    :root {
      --bg-main: #f4f8fc;
      --surface: #ffffff;
      --surface-2: #eef3f8;
      --border: #d9e3ee;
      --text-main: #1e293b;
      --text-muted: #4b5563;
      --brand: #1f6fb2;
      --brand-soft: #d9ebfb;
      --ai-bubble: #eef2f6;
      --disclaimer-bg: #fff5d9;
      --disclaimer-border: #f0d48a;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(180deg, #f8fbff 0%, var(--bg-main) 100%);
      color: var(--text-main);
      height: 100vh;
      display: flex;
      justify-content: center;
      padding: 16px;
    }

    .app-shell {
      width: min(980px, 100%);
      height: 100%;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 10px 30px rgba(31, 64, 99, 0.08);
    }

    .header {
      padding: 18px 20px 12px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
    }

    .title {
      margin: 0;
      font-size: 1.5rem;
      font-weight: 700;
      color: #1f4f7a;
      letter-spacing: 0.2px;
    }

    .disclaimer {
      margin-top: 10px;
      padding: 10px 12px;
      border: 1px solid var(--disclaimer-border);
      border-radius: 10px;
      background: var(--disclaimer-bg);
      color: #6d4f00;
      font-size: 0.9rem;
      line-height: 1.45;
    }

    .chat-wrapper {
      flex: 1;
      min-height: 0;
      background: var(--surface-2);
      padding: 16px;
      display: flex;
      flex-direction: column;
    }

    .chat-container {
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding-right: 4px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .message-row {
      display: flex;
      width: 100%;
    }

    .message-row.user {
      justify-content: flex-end;
    }

    .message-row.ai {
      justify-content: flex-start;
    }

    .bubble {
      max-width: min(75ch, 85%);
      border-radius: 14px;
      padding: 10px 12px;
      font-size: 0.95rem;
      line-height: 1.45;
      white-space: pre-wrap;
      word-break: break-word;
      border: 1px solid transparent;
    }

    .bubble.user {
      background: var(--brand-soft);
      border-color: #c7def6;
      color: #0f3558;
      border-bottom-right-radius: 4px;
    }

    .bubble.ai {
      background: var(--ai-bubble);
      border-color: #dbe4ee;
      color: #27364a;
      border-bottom-left-radius: 4px;
    }

    .typing {
      font-size: 0.84rem;
      color: var(--text-muted);
      margin-top: 8px;
      display: none;
    }

    .composer {
      position: sticky;
      bottom: 0;
      border-top: 1px solid var(--border);
      background: var(--surface);
      padding: 12px;
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }

    .input {
      flex: 1;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
      font-size: 0.95rem;
      resize: none;
      min-height: 44px;
      max-height: 140px;
      outline: none;
      color: var(--text-main);
      background: #ffffff;
    }

    .input:focus {
      border-color: #6ca2d6;
      box-shadow: 0 0 0 3px rgba(58, 127, 193, 0.15);
    }

    .send-btn {
      border: none;
      background: var(--brand);
      color: #ffffff;
      font-weight: 600;
      font-size: 0.95rem;
      border-radius: 12px;
      padding: 10px 16px;
      min-height: 44px;
      cursor: pointer;
      transition: background 0.2s ease, transform 0.1s ease;
    }

    .send-btn:hover {
      background: #1a5f98;
    }

    .send-btn:active {
      transform: translateY(1px);
    }

    .send-btn:disabled {
      background: #96b8d8;
      cursor: not-allowed;
    }

    @media (max-width: 640px) {
      body {
        padding: 0;
      }

      .app-shell {
        border-radius: 0;
        border-left: none;
        border-right: none;
      }

      .header {
        padding: 14px;
      }

      .chat-wrapper {
        padding: 12px;
      }

      .composer {
        padding: 10px;
      }
    }
  </style>
</head>
<body>
  <main class="app-shell">
    <header class="header">
      <h1 class="title">MedAI Assistant</h1>
      <div class="disclaimer">
        Disclaimer: This AI is for educational purposes only and does not provide professional medical advice, diagnosis, or treatment.
      </div>
    </header>

    <section class="chat-wrapper">
      <div id="chatContainer" class="chat-container">
        <div class="message-row ai">
          <div class="bubble ai">Hello, I am MedAI Assistant. How can I help you today?</div>
        </div>
      </div>
      <div id="typingIndicator" class="typing">AI is typing...</div>
    </section>

    <section class="composer">
      <textarea id="messageInput" class="input" placeholder="Type your medical question..." rows="1"></textarea>
      <button id="sendButton" class="send-btn" type="button">Send</button>
    </section>
  </main>

  <script>
    const chatContainer = document.getElementById("chatContainer");
    const messageInput = document.getElementById("messageInput");
    const sendButton = document.getElementById("sendButton");
    const typingIndicator = document.getElementById("typingIndicator");

    function appendMessage(role, text) {
      const row = document.createElement("div");
      row.className = "message-row " + role;

      const bubble = document.createElement("div");
      bubble.className = "bubble " + role;
      bubble.textContent = text;

      row.appendChild(bubble);
      chatContainer.appendChild(row);
      chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function setLoadingState(isLoading) {
      sendButton.disabled = isLoading;
      messageInput.disabled = isLoading;
      typingIndicator.style.display = isLoading ? "block" : "none";
      if (!isLoading) {
        messageInput.focus();
      }
    }

    function autoResizeInput() {
      messageInput.style.height = "auto";
      messageInput.style.height = Math.min(messageInput.scrollHeight, 140) + "px";
    }

    async function sendMessage() {
      const message = messageInput.value.trim();
      if (!message) return;

      appendMessage("user", message);
      messageInput.value = "";
      autoResizeInput();
      setLoadingState(true);

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: message })
        });

        if (!response.ok) {
          throw new Error("Request failed with status " + response.status);
        }

        const data = await response.json();
        appendMessage("ai", data.response || "No response from AI.");
      } catch (error) {
        appendMessage("ai", "Sorry, an error occurred while contacting the server.");
      } finally {
        setLoadingState(false);
      }
    }

    sendButton.addEventListener("click", sendMessage);

    messageInput.addEventListener("input", autoResizeInput);

    messageInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
      }
    });
  </script>
</body>
</html>
"""


def load_local_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"model.safetensors not found at: {MODEL_FILE}. "
            "Please place model.safetensors in the same folder as main.py or set MODEL_DIR."
        )

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    load_kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
    if has_cuda:
        load_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, **load_kwargs)
    if not has_cuda:
        model.to("cpu")
    model.eval()
    return tokenizer, model


try:
    TOKENIZER, MODEL = load_local_model()
    MODEL_LOAD_ERROR = None
except Exception as exc:
    TOKENIZER, MODEL = None, None
    MODEL_LOAD_ERROR = str(exc)


def _model_device():
    return next(MODEL.parameters()).device


def generate_ai_response(user_message: str) -> str:
    """
    Replace this function with your local LLM inference call.
    """
    if MODEL_LOAD_ERROR is not None:
        return f"Model failed to load: {MODEL_LOAD_ERROR}"

    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": user_message.strip()},
    ]
    prompt = TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = TOKENIZER(prompt, return_tensors="pt")
    inputs = {key: value.to(_model_device()) for key, value in inputs.items()}

    start = time.time()
    with torch.inference_mode():
        output = MODEL.generate(
            **inputs,
            max_new_tokens=384,
            do_sample=False,
            pad_token_id=TOKENIZER.pad_token_id,
            eos_token_id=TOKENIZER.eos_token_id,
        )
    _ = time.time() - start

    generated_ids = output[0][inputs["input_ids"].shape[1] :]
    response = TOKENIZER.decode(generated_ids, skip_special_tokens=True).strip()
    return response or "I could not generate a response for that input."


@app.route("/", methods=["GET"])
def index():
    return render_template_string(PAGE_TEMPLATE)


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    user_message = (payload.get("message") or "").strip()

    if not user_message:
        return jsonify({"response": "Please enter a message first."}), 400

    ai_response = generate_ai_response(user_message)
    return jsonify({"response": ai_response})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
