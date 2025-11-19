# agent.py
import os
import re
import sqlite3
import requests
import inspect
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# -----------------------
# Database helpers
# -----------------------
DB_PATH = "user_data.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # Updated user profile schema with more detailed fields
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        email TEXT PRIMARY KEY,
        name TEXT,
        preferences TEXT,
        medical_history TEXT,
        clinic_visits TEXT,
        dietary_preferences TEXT,
        medications TEXT
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS conversations (
        user_email TEXT,
        user_message TEXT,
        bot_response TEXT,
        timestamp TEXT
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS logs (
        user_email TEXT,
        query TEXT,
        timestamp TEXT,
        frequency INTEGER DEFAULT 1
    )""")
    conn.commit()
    # seed mock users
    seed = [
        ("alice@example.com", "Alice", "vegetarian; likes yoga", "Asthma; allergic to pollen", "General Hospital (2023)", "Vegetarian", "Albuterol"),
        ("bob@example.com", "Bob", "gluten-free; runner", "No major issues", "Downtown Clinic (2022)", "Gluten-free", "None")
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO users (email, name, preferences, medical_history, clinic_visits, dietary_preferences, medications) VALUES (?, ?, ?, ?, ?, ?, ?)",
        seed
    )
    conn.commit()
    conn.close()

def fetch_user_profile_by_email(email: str) -> str:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name, preferences, medical_history, clinic_visits, dietary_preferences, medications FROM users WHERE email = ?", (email,))
    r = cur.fetchone()
    conn.close()
    if not r:
        return ""
    name, prefs, med_hist, visits, diet, meds = r
    profile = f"Name: {name}\nPreferences: {prefs}\nMedical History: {med_hist}\nClinic Visits: {visits}\nDietary Preferences: {diet}\nMedications: {meds}"
    return profile

def log_query(user_email: str, query: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat() + "Z"
    cur.execute("SELECT frequency FROM logs WHERE user_email=? AND query=?", (user_email, query))
    r = cur.fetchone()
    if r:
        freq = r[0] + 1
        cur.execute("UPDATE logs SET frequency=?, timestamp=? WHERE user_email=? AND query=?",
                    (freq, now, user_email, query))
    else:
        cur.execute("INSERT INTO logs (user_email, query, timestamp, frequency) VALUES (?, ?, ?, ?)",
                    (user_email, query, now, 1))
    conn.commit()
    conn.close()

def get_last_conversation(user_email: str) -> str:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT user_message, bot_response, timestamp
        FROM conversations
        WHERE user_email = ?
        ORDER BY timestamp DESC
        LIMIT 3
    """, (user_email,))
    rows = cur.fetchall()
    conn.close()
    if not rows:
        return ""
    lines = []
    for user_msg, bot_resp, ts in rows:
        lines.append(f"{ts}: User: {user_msg} | Bot: {bot_resp}")
    return "\n".join(lines)

# -----------------------
# Google Maps helpers
# -----------------------
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

def geocode_location(place: str):
    if not GOOGLE_MAPS_API_KEY:
        return None, None
    try:
        url = "https://maps.googleapis.com/maps/api/geocode/json"
        resp = requests.get(url, params={"address": place, "key": GOOGLE_MAPS_API_KEY}, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") == "OK" and data.get("results"):
            loc = data["results"][0]["geometry"]["location"]
            return float(loc["lat"]), float(loc["lng"])
    except Exception:
        pass
    return None, None

def fetch_nearby_clinics(location) -> str:
    if not GOOGLE_MAPS_API_KEY:
        return "Google Maps API key not configured."
    lat = lng = None
    if isinstance(location, (list, tuple)) and len(location) >= 2:
        try:
            lat, lng = float(location[0]), float(location[1])
        except Exception:
            lat = lng = None
    elif isinstance(location, str):
        s = location.strip()
        if "," in s:
            parts = [p.strip() for p in s.split(",") if p.strip()]
        else:
            parts = s.split()
        if len(parts) == 2:
            try:
                lat, lng = float(parts[0]), float(parts[1])
            except Exception:
                lat = lng = None
        if lat is None or lng is None:
            lat, lng = geocode_location(s)
            if lat is None:
                return "Couldn't determine coordinates for that location."
    else:
        return "Unsupported location format."
    try:
        url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
        params = {"location": f"{lat},{lng}", "radius": 5000, "keyword": "clinic|hospital", "key": GOOGLE_MAPS_API_KEY}
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        return f"Google Places API error: {e}"
    results = data.get("results", [])
    if not results:
        return "No clinics/hospitals found within 5km."
    out = []
    for p in results[:8]:
        name = p.get("name", "Unknown")
        vicinity = p.get("vicinity") or p.get("formatted_address", "")
        rating = p.get("rating")
        out.append(f"{name}{' — ' + vicinity if vicinity else ''}{' (rating: ' + str(rating) + ')' if rating else ''}")
    return "Nearby clinics/hospitals:\n" + "\n".join(f"- {o}" for o in out)

# -----------------------
# Memory Adapter
# -----------------------
class MemoryAdapter:
    def __init__(self, return_messages: bool = False):
        self.return_messages = return_messages
        self.history = []
        self._mode = "fallback"
        self._mem = None
        self._checkpointer = None

        try:
            from langgraph.checkpoint.memory import InMemorySaver
            self._checkpointer = InMemorySaver()
            self._mode = "langgraph"
        except Exception:
            self._mode = "fallback"

    def save_context(self, inputs, outputs):
        inp = str(inputs.get("input", "") if isinstance(inputs, dict) else inputs)
        out = str(outputs.get("output", "") if isinstance(outputs, dict) else outputs)
        entry = {"input": inp, "output": out, "ts": datetime.utcnow().isoformat() + "Z"}
        self.history.append(entry)
        if self._mode == "langchain" and self._mem:
            try:
                self._mem.save_context({"input": inp}, {"output": out})
            except:
                pass
        elif self._mode == "langgraph" and self._checkpointer:
            try:
                state = {"history": self.history}
                if hasattr(self._checkpointer, "save"):
                    self._checkpointer.save("default", state)
            except:
                pass

    def load_memory_variables(self, inputs=None):
        hist = self.history
        if self._mode == "langgraph" and self._checkpointer:
            try:
                state = getattr(self._checkpointer, "load", lambda x: None)("default")
                if isinstance(state, dict) and "history" in state:
                    hist = state.get("history", hist)
            except:
                pass
        joined = "\n".join(f"{e.get('ts','')}: User: {e.get('input','')} | Bot: {e.get('output','')}" for e in hist[-50:])
        return {"history": joined}

    @property
    def buffer(self):
        return self.load_memory_variables().get("history", "")

global_memory = MemoryAdapter(return_messages=False)

# -----------------------
# LangChain / LLM setup
# -----------------------
# Try the usual imports (work with either package naming)
try:
    from langchain.chat_models import ChatOpenAI
except Exception:
    try:
        from langchain_openai import ChatOpenAI
    except Exception:
        ChatOpenAI = None

import inspect

llm = None
if ChatOpenAI:
    try:
        _llm_init_params = inspect.signature(ChatOpenAI.__init__).parameters
    except Exception:
        _llm_init_params = {}
    llm_kwargs = {"temperature": 0}
    if "model_name" in _llm_init_params:
        llm_kwargs["model_name"] = "gpt-5-nano"
    elif "model" in _llm_init_params:
        llm_kwargs["model"] = "gpt-5-nano"
    else:
        llm_kwargs["model_name"] = "gpt-5-nano"

    if os.getenv("OPENAI_API_KEY"):
        # best-effort param name
        if "openai_api_key" in _llm_init_params:
            llm_kwargs["openai_api_key"] = os.getenv("OPENAI_API_KEY")
        elif "api_key" in _llm_init_params:
            llm_kwargs["api_key"] = os.getenv("OPENAI_API_KEY")
        else:
            llm_kwargs["openai_api_key"] = os.getenv("OPENAI_API_KEY")
    try:
        llm = ChatOpenAI(**llm_kwargs)
    except Exception as e:
        print("Warning: ChatOpenAI init failed:", e)
        llm = None
else:
    llm = None

# -----------------------
# Robust response extractor
# -----------------------
def robust_extract_content(response) -> str:
    """
    Try to extract a natural-language string from various response types:
    - str
    - langchain message objects (AIMessage/HumanMessage)
    - dicts with 'content', 'text', 'output', 'choices', 'messages'
    - LLMResult-like objects with .generations
    - lists (take last item's string)
    """
    try:
        # 1) None
        if response is None:
            return ""

        # 2) plain str
        if isinstance(response, str):
            return response.strip()

        # 3) if object has 'content' attribute (AIMessage etc)
        if hasattr(response, "content"):
            try:
                return str(response.content).strip()
            except Exception:
                pass

        # 4) LLMResult / agent return with 'generations'
        if hasattr(response, "generations"):
            try:
                gens = response.generations
                if isinstance(gens, (list, tuple)) and len(gens) > 0:
                    first = gens[0]
                    # language model wrappers often have .text
                    if isinstance(first, (list, tuple)):
                        candidate = first[0]
                    else:
                        candidate = first
                    if hasattr(candidate, "text"):
                        return str(candidate.text).strip()
            except Exception:
                pass

        # 5) dict-like structures
        if isinstance(response, dict):
            # common keys
            for key in ("output", "content", "text", "reply", "answer"):
                if key in response and isinstance(response[key], str) and response[key].strip():
                    return response[key].strip()
            # choices -> text
            if "choices" in response and isinstance(response["choices"], (list, tuple)) and len(response["choices"]) > 0:
                first = response["choices"][0]
                if isinstance(first, dict) and "text" in first:
                    return str(first["text"]).strip()
            # messages: find last message with content
            if "messages" in response and isinstance(response["messages"], (list, tuple)):
                for msg in reversed(response["messages"]):
                    # msg might be dict or object
                    if isinstance(msg, dict):
                        if "content" in msg and isinstance(msg["content"], str) and msg["content"].strip():
                            return msg["content"].strip()
                        if "text" in msg and isinstance(msg["text"], str) and msg["text"].strip():
                            return msg["text"].strip()
                    else:
                        if hasattr(msg, "content") and getattr(msg, "content"):
                            return str(getattr(msg, "content")).strip()

        # 6) list/tuple -> join last non-empty element
        if isinstance(response, (list, tuple)):
            for item in reversed(response):
                candidate = robust_extract_content(item)
                if candidate:
                    return candidate

        # 7) fallback to string representation (cleaned)
        s = str(response)
        # Strip boilerplate like object repr markers
        s = re.sub(r"\\s+", " ", s).strip()
        return s[:4000]
    except Exception:
        try:
            return str(response)[:4000]
        except Exception:
            return ""

# -----------------------
# Helper functions (sanitizer kept for minor cleaning)
# -----------------------
def sanitize_response_text(resp: str) -> str:
    if isinstance(resp, dict):
        resp = resp.get("text") or str(resp)
    return re.sub(r"content\s*=\s*'[^']*'|content\s*=\s*\"[^\"]*\"", "", str(resp)).strip()[:4000]

# -----------------------
# Low-level tools
# -----------------------
try:
    from langchain.agents import create_agent
    from langchain.tools import tool
except Exception:
    # If langchain isn't installed, define minimal no-op decorator to keep code importable.
    def tool(name=None, description=None):
        def deco(f):
            return f
        return deco
    def create_agent(*args, **kwargs):
        # Minimal fallback agent factory - returns an object with .invoke that echoes input
        class FallbackAgent:
            def __init__(self, name="agent"):
                self.name = name
            def invoke(self, payload):
                # payload may be dict with messages
                if isinstance(payload, dict) and "messages" in payload:
                    msgs = payload["messages"]
                    if isinstance(msgs, (list, tuple)) and len(msgs) > 0:
                        # return last user message as a string
                        for m in reversed(msgs):
                            if isinstance(m, dict) and m.get("role") == "user":
                                return f"Fallback reply (no LLM): {m.get('content','')}"
                return "Fallback reply (no LLM)"
        return FallbackAgent()

last_tool_calls = []

@tool("get_user_profile", description="Fetch user profile (email). Returns profile text.")
def tool_get_user_profile(email: str) -> str:
    last_tool_calls.append(("get_user_profile", email))
    return fetch_user_profile_by_email(email)

@tool("find_clinics", description="Fetch nearby clinics (input: place name or coords)")
def tool_find_clinics(location: str) -> str:
    last_tool_calls.append(("find_clinics", location))
    return fetch_nearby_clinics(location)

# -----------------------
# Sub-agents
# -----------------------
personal_agent = create_agent(
    model=llm,
    name="Personal Agent",
    system_prompt="You are the Personal Agent: answer profile-specific questions concisely. Use get_user_profile tool as needed.",
    tools=[tool_get_user_profile],
)
clinical_agent = create_agent(
    model=llm,
    name="Clinical Agent",
    system_prompt="You are the Clinical Agent: assist with location and emergency queries. Use find_clinics tool if needed.",
    tools=[tool_find_clinics],
)
faq_agent = create_agent(
    model=llm,
    name="FAQ Agent",
    system_prompt="You are the FAQ Agent: answer general health and nutrition questions succinctly.",
    tools=[],
)

# -----------------------
# Wrapper tools (corrected)
# -----------------------
@tool("personal_wrapper", description="High-level wrapper for Personal Agent.")
def tool_personal_wrapper(payload: str) -> str:
    last_tool_calls.append(("Personal Agent (wrapper)", payload))
    email = None
    question = payload
    if "::" in payload:
        email, question = [p.strip() for p in payload.split("::", 1)]
    content = f"[email={email}] {question}" if email else question
    resp = personal_agent.invoke({"messages": [{"role": "user", "content": content}]})
    return robust_extract_content(resp)

@tool("clinical_wrapper", description="High-level wrapper for Clinical Agent.")
def tool_clinical_wrapper(payload: str) -> str:
    last_tool_calls.append(("Clinical Agent (wrapper)", payload))
    resp = clinical_agent.invoke({"messages": [{"role": "user", "content": payload}]})
    return robust_extract_content(resp)

@tool("faq_wrapper", description="High-level wrapper for FAQ Agent.")
def tool_faq_wrapper(payload: str) -> str:
    last_tool_calls.append(("FAQ Agent (wrapper)", payload))
    resp = faq_agent.invoke({"messages": [{"role": "user", "content": payload}]})
    return robust_extract_content(resp)

# -----------------------
# Supervisor agent
# -----------------------
supervisor_system_prompt = """
You are a Supervisor Agent whose job is to help the user. You have access to high-level tools:
personal_wrapper, clinical_wrapper, faq_wrapper.

- If user's question needs profile info, call personal_wrapper with 'email::question'.
- If user needs clinic/location/emergency help, call clinical_wrapper.
- For general health questions, call faq_wrapper.
- For conversation history queries, retrieve the conversation log.
When you finish, produce a concise assistant response.
"""
supervisor_agent = create_agent(
    model=llm,
    name="Supervisor Agent",
    system_prompt=supervisor_system_prompt,
    tools=[tool_personal_wrapper, tool_clinical_wrapper, tool_faq_wrapper],
)

# -----------------------
# Summarize last conversation
# -----------------------
def summarize_last_conversation(user_email: str) -> str:
    hist = get_last_conversation(user_email)
    if not hist:
        return "No conversation history found."
    prompt = f"""
Summarize the following conversation concisely, highlighting key points and advice:

{hist}
"""
    # call LLM/agent directly
    try:
        resp = llm([{"role": "user", "content": prompt}]) if llm else {"output": f"LLM fallback: {prompt}"}
    except Exception:
        resp = {"output": f"LLM fallback: {prompt}"}
    summary = robust_extract_content(resp)
    return sanitize_response_text(summary)

# -----------------------
# Top-level query handler
# -----------------------
def handle_user_query_agentic(user_email: str, user_query: str):
    """
    Main entrypoint: returns (agent_used_str, answer_text_str)
    """
    global last_tool_calls
    last_tool_calls.clear()

    # Handle last conversation request
    if re.search(r"last conversation", user_query, flags=re.I):
        summary = summarize_last_conversation(user_email)
        agent_used = "Supervisor"
        log_query(user_email, user_query)
        now = datetime.utcnow().isoformat() + "Z"
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("INSERT INTO conversations VALUES (?,?,?,?)", (user_email, user_query, summary, now))
        conn.commit()
        conn.close()
        return agent_used, summary

    # Incorporate memory
    memory_context = getattr(global_memory, "buffer", "")
    prompt = (memory_context + "\nHuman: " if memory_context else "") + f"[email={user_email}] {user_query}"

    # Supervisor agent invoke
    try:
        resp = supervisor_agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    except Exception as e:
        # if invoke fails, fallback to calling llm directly
        try:
            if llm:
                resp = llm([{"role": "user", "content": prompt}])
            else:
                resp = f"Supervisor fallback (no LLM): {prompt}"
        except Exception as _:
            resp = f"Supervisor error: {e}"

    # Extract final plain-text answer (robust)
    answer_text = robust_extract_content(resp)
    answer_text = sanitize_response_text(answer_text)

    # Determine agent used
    agent_used = "Supervisor"
    for name, payload in reversed(last_tool_calls):
        if "Personal" in name or "get_user_profile" in name:
            agent_used = "Personal Agent"
            break
        if "Clinical" in name or "find_clinics" in name:
            agent_used = "Clinical Agent"
            break
        if "FAQ" in name:
            agent_used = "FAQ Agent"
            break

    # Log query & conversation
    log_query(user_email, user_query)
    now = datetime.utcnow().isoformat() + "Z"
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO conversations VALUES (?,?,?,?)", (user_email, user_query, answer_text, now))
    conn.commit()
    conn.close()

    # Update memory
    try:
        global_memory.save_context({"input": user_query}, {"output": answer_text})
    except Exception:
        pass

    return agent_used, answer_text

# Expose functions for import
__all__ = [
    "init_db",
    "handle_user_query_agentic",
    "fetch_user_profile_by_email",
    "summarize_last_conversation",
    "fetch_nearby_clinics"
]
