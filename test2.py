# app.py
from flask import Flask, request, jsonify, abort
from uuid import uuid4
import redis, sqlite3, os, json, subprocess, tempfile
from datetime import datetime

app = Flask(__name__)

# Simple stores (replace with real DBs)
REDIS = redis.Redis(host='65.2.130.39', port=6379, db=0, decode_responses=True)
CHAT_PREFIX = "chat:"


def now_iso():
    return datetime.utcnow().isoformat() + "Z"


# Utility: load/save chat
def create_chat(user_id, title=None):
    chat_id = str(uuid4())
    chat = {
        "chat_id": chat_id,
        "user_id": user_id,
        "title": title or "Untitled",
        "created_at": now_iso(),
        "messages": [],
    }
    REDIS.set(CHAT_PREFIX + chat_id, json.dumps(chat))
    return chat


def get_chat(chat_id):
    raw = REDIS.get(CHAT_PREFIX + chat_id)
    if not raw:
        return None
    return json.loads(raw)


def save_chat(chat):
    REDIS.set(CHAT_PREFIX + chat["chat_id"], json.dumps(chat))


@app.route("/chat/create", methods=["POST"])
def api_create_chat():
    user_id = request.json.get("user_id", "anon")
    title = request.json.get("title")
    chat = create_chat(user_id, title)
    return jsonify(chat)


@app.route("/chat/<chat_id>/message", methods=["POST"])
def api_message(chat_id):
    """User sends a message. We:
    - append to chat
    - run RAG retrieval (if available)
    - call LLM to produce answer
    - optionally run tool (code execution / DB) if LLM asks for it (tool pattern)
    """
    chat = get_chat(chat_id)
    if not chat:
        abort(404)
    user_text = request.json.get("text")
    if not user_text:
        abort(400)
    msg = {"id": str(uuid4()), "role": "user", "text": user_text, "ts": now_iso()}
    chat["messages"].append(msg)
    save_chat(chat)

    # Build context: last N messages
    context = get_recent_messages(chat, n=10)

    # RAG: retrieve relevant docs/chunks (pseudo)
    retrieved = retrieve_relevant_chunks(user_text, chat)  # implement later

    # Compose prompt
    prompt = compose_prompt(context, retrieved, user_text)

    # Call LLM (synchronous)
    assistant_text = llm_call(prompt)

    # If assistant_text includes a tool call like RUN_SQL:... handle it
    # naive detection:
    if assistant_text.startswith("RUN_SQL:"):
        sql = assistant_text[len("RUN_SQL:") :].strip()
        res = run_sql_for_chat(chat, sql)
        tool_msg = {"id": str(uuid4()), "role": "tool", "text": res, "ts": now_iso()}
        chat["messages"].append(tool_msg)
        # Optionally call LLM again with tool result
        prompt2 = compose_prompt(
            chat["messages"][-6:], [], "Tool returned. Please finalize answer."
        )
        assistant_text = llm_call(prompt2)

    assistant_msg = {
        "id": str(uuid4()),
        "role": "assistant",
        "text": assistant_text,
        "ts": now_iso(),
    }
    chat["messages"].append(assistant_msg)
    save_chat(chat)
    return jsonify({"assistant": assistant_text})


# Upload file for RAG
@app.route("/chat/<chat_id>/upload", methods=["POST"])
def api_upload(chat_id):
    chat = get_chat(chat_id)
    if not chat:
        abort(404)
    file = request.files.get("file")
    if not file:
        abort(400)
    fname = f"/tmp/{uuid4()}_{file.filename}"
    file.save(fname)
    # Process: chunk -> embed -> store in vector DB with metadata chat_id
    process_and_store_file(fname, chat_id, filename=file.filename)
    chat.setdefault("uploaded_files", []).append(file.filename)
    save_chat(chat)
    return jsonify({"ok": True})


# Connect DB (store encrypted connection string, do not expose)
@app.route("/chat/<chat_id>/connect_db", methods=["POST"])
def api_connect_db(chat_id):
    chat = get_chat(chat_id)
    if not chat:
        abort(404)
    conn_str = request.json.get("connection_string")
    if not conn_str:
        abort(400)
    # STORE SECURELY: encrypt and store only as token ref. For demo, store raw (DON'T in production)
    chat.setdefault("dbs", []).append({"id": str(uuid4()), "conn": conn_str})
    save_chat(chat)
    return jsonify({"ok": True})


def get_recent_messages(chat, n=8):
    return chat["messages"][-n:]


# ---- stubbed functions (implement per infra) ----
def retrieve_relevant_chunks(query, chat):
    return []


def compose_prompt(context_msgs, retrieved_chunks, user_text):
    # turn into single prompt string
    return (
        "SYSTEM: You are a helpful assistant.\n"
        + "\n".join(m["role"] + ":" + m["text"] for m in context_msgs)
        + "\n\nRETRIEVED:\n"
        + str(retrieved_chunks)
        + "\n\nUSER: "
        + user_text
    )


def llm_call(prompt):
    # call your model (OpenAI, local, etc.). Replace with actual API call.
    return (
        "SAMPLE_ANSWER: I would do X. If you want SQL run, prefix with RUN_SQL: <sql>"
    )


def run_sql_for_chat(chat, sql):
    # find a DB to run on (for demo pick first). DO NOT allow DROP/DELETE in production.
    dbs = chat.get("dbs", [])
    if not dbs:
        return "No DB connected."
    conn_str = dbs[0]["conn"]
    # VERY DANGEROUS: naive execution — use a read-only account and restrict statements
    # Example: using sqlite for demo:
    try:
        conn = sqlite3.connect(conn_str)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(1000)
        return json.dumps(rows, default=str)[:4000]  # truncate
    except Exception as e:
        return f"SQL_ERROR: {e}"


def process_and_store_file(path, chat_id, filename):
    # parse, chunk, embed, store to vector DB with metadata {"chat_id":..., "filename":...}
    pass


if __name__ == "__main__":
    app.run(debug=True, port=5000)
