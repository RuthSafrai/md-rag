"""Chat UI (Gradio). Every question runs through DocsQAWorkflow
(Stage B: validations + retry, Stage C: Router to the structured data).

The UI presents the system as an agent: a header that says what it is, a side panel
that explains how it works, and on every answer a collapsible "agent route" that shows
the steps the workflow actually took (from QAResult.trace).
"""
import json
import time
from pathlib import Path

import gradio as gr
from gradio import ChatMessage

from config import KNOWLEDGE_PATH
from query_workflow import QAResult, build_workflow, format_result

ASSETS = Path(__file__).resolve().parent / "assets"

workflow = build_workflow()   # built once; every run gets its own Context (State)


# ============================================================== knowledge stats (for the header)
def knowledge_stats() -> dict:
    """Files per tool and item counts from knowledge.json (empty if it was not extracted yet)."""
    if not KNOWLEDGE_PATH.exists():
        return {"files": 0, "tools": {}, "items": 0}
    data = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    tools = {s["tool"]: len(s["files"]) for s in data["sources"]}
    return {
        "files": sum(tools.values()),
        "tools": tools,
        "items": sum(len(v) for v in data["items"].values()),
    }


STATS = knowledge_stats()
TOOL_LABELS = {"claude_code": "Claude Code", "kiro": "Kiro", "shared": "תיעוד משותף"}


# ============================================================== agent route (the "thinking" panel)
STEP_ICONS = {
    "validate_question": "✅", "route": "🧭", "structured_query": "🗂️",
    "structured_answer": "💬", "retrieve": "🔎", "rerank": "📊",
    "rewrite_query": "✏️", "synthesize": "✍️",
}
ROUTE_TITLES = {
    "semantic": "חיפוש סמנטי בתיעוד",
    "structured": "שליפה מהנתונים המובנים (SQL)",
    "structured->semantic": "SQL ללא תוצאות ← חיפוש סמנטי",
}


def format_trace(trace: list[str]) -> str:
    """One line per workflow step, with an icon. Long SQL is cut: the full query is in the answer."""
    if not trace:   # stopped in validate_question before the trace started
        return "🛑 validate_question: השאלה ריקה או קצרה מדי, ולכן לא נשלחה לשום מודל."
    lines = []
    for line in trace:
        step = line.split(":", 1)[0].split(" #")[0].strip()
        text = line if len(line) <= 220 else line[:220] + " …"
        lines.append(f"{STEP_ICONS.get(step, '•')} {text}")
    return "\n\n".join(lines)


def route_title(result: QAResult) -> str:
    if result.status == "invalid_input":
        return "🛑 הקלט נעצר בבדיקה, בלי פנייה ל-API"
    return f"🧭 מסלול הסוכן: {ROUTE_TITLES.get(result.route, result.route)}"


# ============================================================== chat handler
async def chat(message: str, history):
    """Streams two stages: a pending "thinking" bubble, then the route + the answer."""
    thinking = ChatMessage(
        content="בודק את השאלה, בוחר דרך חיפוש ואוסף מקורות…",
        metadata={"title": "🧠 הסוכן חושב…", "status": "pending"},
    )
    yield [thinking]

    started = time.perf_counter()
    try:
        result: QAResult = await workflow.run(question=message)
    except Exception as e:
        print(f"[error] {type(e).__name__}: {e}")   # full details go to the terminal
        yield [ChatMessage(content="⚠️ אירעה שגיאה בפנייה לשירות. נסי שוב בעוד רגע.")]
        return

    route = ChatMessage(
        content=format_trace(result.trace),
        metadata={"title": route_title(result), "status": "done",
                  "duration": round(time.perf_counter() - started, 1)},
    )
    yield [route, ChatMessage(content=format_result(result))]


# ============================================================== page content
tools_html = "".join(
    f'<li><span>{TOOL_LABELS.get(t, t)}</span><b>{n} קבצים</b></li>' for t, n in STATS["tools"].items()
)

HERO = f"""
<div class="hero">
  <div class="hero-orb" aria-hidden="true">
    <svg viewBox="0 0 64 64"><path d="M32 6 L38 26 L58 32 L38 38 L32 58 L26 38 L6 32 L26 26 Z"/></svg>
  </div>
  <div class="hero-text">
    <span class="live"><i></i> סוכן AI · מחובר לתיעוד</span>
    <h1>מה הולך פה?</h1>
    <p>סוכן AI שקורא את קבצי ה-md שכלי הקוד <b>Claude Code</b> ו-<b>Kiro</b> כותבים תוך כדי עבודה,
       ועונה על שאלות עליהם: החלטות, כללים, אזורים רגישים וסתירות בין הכלים. כל תשובה מגיעה עם מקורות.</p>
    <div class="chips">
      <span>🧭 Router</span><span>🔎 חיפוש סמנטי</span><span>🗂️ נתונים מובנים</span>
      <span>✏️ ניסוח מחדש</span><span>⚖️ זיהוי סתירות</span>
    </div>
  </div>
  <div class="hero-stats">
    <div><b>{STATS["files"]}</b><span>קבצי תיעוד</span></div>
    <div><b>{len(STATS["tools"])}</b><span>מקורות</span></div>
    <div><b>{STATS["items"]}</b><span>פריטים מובנים</span></div>
  </div>
</div>
"""

SIDEBAR = f"""
<div class="side">
  <h3>איך הסוכן עובד</h3>
  <ol class="steps">
    <li><span>1</span><div><b>בודק את השאלה</b><small>קלט ריק או ארוך מדי נעצר מיד</small></div></li>
    <li><span>2</span><div><b>מחליט איך לחפש</b><small>ה-Router בוחר: חיפוש בטקסט, או שליפה מטבלאות</small></div></li>
    <li><span>3</span><div><b>אוסף מידע</b><small>Pinecone + Rerank, או SQL על החלטות, כללים ואזהרות</small></div></li>
    <li><span>4</span><div><b>מנסה שוב אם צריך</b><small>תוצאה חלשה? מנסח את השאלה מחדש ומחפש שוב</small></div></li>
    <li><span>5</span><div><b>עונה עם מקורות</b><small>באותה שפה של השאלה, ומצביע על סתירות</small></div></li>
  </ol>
  <p class="tip">💡 לחצי על <b>🧭 מסלול הסוכן</b> מעל כל תשובה כדי לראות בדיוק אילו צעדים הוא עשה.</p>
  <h3>מקורות ידע</h3>
  <ul class="tools">{tools_html or '<li><span>עדיין לא הורץ extract.py</span></li>'}</ul>
</div>
"""

WELCOME = """
<div class="welcome">
  <img src="/gradio_api/file=ASSET_AGENT" alt="" />
  <h2>שלום, אני סוכן התיעוד 👋</h2>
  <p>שאלי אותי מה הוחלט בפרויקט, אילו כללים קיימים, מה מסומן כרגיש,
     או מה Claude Code ו-Kiro אומרים על נושא מסוים.</p>
</div>
""".replace("ASSET_AGENT", str(ASSETS / "agent.svg").replace("\\", "/"))

FOOTER = """
<div class="foot">
  LlamaIndex Workflows · Cohere (Embed, Rerank, Command A) · Pinecone · SQLite ·
  התשובות מבוססות רק על קבצי התיעוד, וייתכנו טעויות. כדאי לבדוק את המקורות.
</div>
"""

CSS = """
.gradio-container{direction:rtl;max-width:1240px !important;margin-inline:auto}
footer{display:none !important}

/* RTL everywhere: Gradio sets direction per component, so the outer container alone is not enough */
.gradio-container .prose, .gradio-container .message, .gradio-container textarea,
.gradio-container input, .gradio-container label, .gradio-container button{direction:rtl;text-align:right}
.gradio-container code, .gradio-container pre{direction:ltr;text-align:left;unicode-bidi:isolate}

.hero{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:22px;align-items:center;
  padding:26px 28px;border-radius:22px;color:#e2e8f0;position:relative;overflow:hidden;
  background:radial-gradient(120% 140% at 100% 0%,#1e3a8a 0%,#0f172a 55%,#020617 100%)}
.hero::after{content:"";position:absolute;inset:auto -10% -60% auto;width:420px;height:420px;
  background:radial-gradient(circle,rgba(34,211,238,.28),transparent 65%);pointer-events:none}
.hero-orb{width:84px;height:84px;border-radius:24px;display:grid;place-items:center;
  background:linear-gradient(135deg,#22d3ee,#6366f1);box-shadow:0 0 0 6px rgba(99,102,241,.18),0 12px 40px rgba(34,211,238,.35)}
.hero-orb svg{width:46px;height:46px;fill:#fff}
@media (prefers-reduced-motion:no-preference){.hero-orb svg{animation:spark 4s ease-in-out infinite}}
@keyframes spark{0%,100%{transform:scale(1) rotate(0)}50%{transform:scale(.88) rotate(45deg)}}
.hero h1{margin:6px 0 6px;font-size:clamp(28px,4vw,40px);line-height:1.1;color:#fff;font-weight:800}
.hero p{margin:0;max-width:62ch;color:#cbd5e1;font-size:16px;line-height:1.6}
.hero b{color:#fff}
.live{display:inline-flex;align-items:center;gap:8px;font-size:13px;color:#a5f3fc;
  background:rgba(34,211,238,.12);border:1px solid rgba(34,211,238,.35);padding:3px 12px;border-radius:999px}
.live i{width:8px;height:8px;border-radius:50%;background:#22d3ee;box-shadow:0 0 10px #22d3ee}
@media (prefers-reduced-motion:no-preference){.live i{animation:pulse 1.8s infinite}}
@keyframes pulse{50%{opacity:.35}}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.chips span{font-size:13px;padding:4px 12px;border-radius:999px;background:rgba(255,255,255,.08);
  border:1px solid rgba(255,255,255,.14);color:#e2e8f0}
.hero-stats{display:grid;gap:10px;position:relative;z-index:1}
.hero-stats div{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);
  border-radius:14px;padding:8px 16px;text-align:center;min-width:110px}
.hero-stats b{display:block;font-size:24px;color:#fff;line-height:1.2}
.hero-stats span{font-size:12px;color:#94a3b8}
@media (max-width:820px){.hero{grid-template-columns:minmax(0,1fr)}.hero-orb{width:60px;height:60px;border-radius:18px}
  .hero-orb svg{width:32px;height:32px}.hero-stats{grid-template-columns:repeat(3,minmax(0,1fr))}.hero-stats div{min-width:0}}

.side{padding:4px 6px;color:var(--body-text-color)}
.side h3{margin:4px 0 12px;font-size:16px}
.steps{list-style:none;padding:0;margin:0 0 14px;display:grid;gap:12px}
.steps li{display:grid;grid-template-columns:28px minmax(0,1fr);gap:10px;align-items:start}
.steps li>span{width:28px;height:28px;border-radius:9px;display:grid;place-items:center;font-size:13px;
  font-weight:700;color:#fff;background:linear-gradient(135deg,#22d3ee,#6366f1)}
.steps b{display:block;font-size:14px}
.steps small{color:var(--body-text-color-subdued);font-size:13px;line-height:1.45}
.tip{font-size:13px;line-height:1.5;padding:10px 12px;border-radius:12px;margin:0 0 16px;
  background:var(--background-fill-secondary);border:1px solid var(--border-color-primary)}
.tools{list-style:none;padding:0;margin:0;display:grid;gap:6px}
.tools li{display:flex;justify-content:space-between;gap:8px;font-size:14px;padding:8px 12px;border-radius:10px;
  background:var(--background-fill-secondary);border:1px solid var(--border-color-primary)}
.tools b{font-weight:500;color:var(--body-text-color-subdued)}

.welcome{text-align:center;padding:24px 12px 4px}
.welcome img{width:64px;height:64px;margin:0 auto 10px;display:block}
.welcome h2{margin:0 0 6px;font-size:22px}
.welcome p{margin:0 auto;max-width:46ch;color:var(--body-text-color-subdued);font-size:15px;line-height:1.6}

.foot{text-align:center;font-size:12px;color:var(--body-text-color-subdued);padding:6px 0 2px}
"""

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Rubik"), "Segoe UI", "Arial", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
).set(block_radius="16px", button_large_radius="12px")


# ============================================================== layout
with gr.Blocks(title="מה הולך פה? · סוכן התיעוד", fill_height=True) as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=360):
            gr.ChatInterface(
                fn=chat,
                chatbot=gr.Chatbot(
                    height=560,
                    rtl=True,
                    layout="bubble",
                    placeholder=WELCOME,
                    avatar_images=(str(ASSETS / "user.svg"), str(ASSETS / "agent.svg")),
                    buttons=["copy"],
                    feedback_options=None,
                ),
                textbox=gr.Textbox(
                    placeholder="שאלי את הסוכן על התיעוד… למשל: אילו החלטות התקבלו לגבי אחסון?",
                    rtl=True, submit_btn=True, show_label=False,
                ),
                examples=[
                    "מה הצבע העיקרי שנבחר לעיצוב?",
                    "איך מתקינים ומריצים את המערכת?",
                    "אילו הנחיות קיימות לגבי RTL?",
                    "תן לי רשימה של כל ההחלטות הטכניות שהתקבלו בפרויקט",
                    "מה ההנחיה העדכנית לגבי שימוש ב-RTL בממשק?",
                    "אילו דברים סומנו כרגישים / לא לגעת בשבוע האחרון?",
                ],
                example_labels=[
                    "🎨 הצבע העיקרי", "🛠️ התקנה והרצה", "↔️ הנחיות RTL",
                    "📋 כל ההחלטות", "🕒 ההנחיה העדכנית", "⚠️ מה רגיש",
                ],
                fill_height=False,
            )
        with gr.Column(scale=1, min_width=260):
            gr.HTML(SIDEBAR)
    gr.HTML(FOOTER)


# dir="rtl" on <html> makes Gradio mirror the whole layout (rows, bubbles, textbox, buttons)
RTL_HEAD = '<script>document.documentElement.dir = "rtl"; document.documentElement.lang = "he";</script>'
RTL_JS = "() => { document.documentElement.dir = 'rtl'; document.documentElement.lang = 'he'; }"

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=RTL_HEAD, js=RTL_JS, allowed_paths=[str(ASSETS)])
