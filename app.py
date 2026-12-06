"""ממשק צ'אט עם Gradio."""
import gradio as gr
from config import RERANK_CUTOFF


from query_engine import build_query_engine, format_sources

engine = build_query_engine()


def chat(message: str, history) -> str:
    if not message or not message.strip():
        return "נא לכתוב שאלה 🙂"
    try:
        response = engine.query(message)
    except Exception as e:
        print(f"[שגיאה] {type(e).__name__}: {e}")   # הפרטים המלאים לטרמינל
        return "⚠️ אירעה שגיאה בפנייה לשירות. נסי שוב בעוד רגע."
    top_score = max((n.score or 0) for n in response.source_nodes)
    warning = ""
    if top_score < RERANK_CUTOFF:
        warning = ("⚠️ *ביטחון נמוך: לא נמצא קטע שעונה ישירות על השאלה. "
                   "התשובה מבוססת על הקטעים הקרובים ביותר.*\n\n")
    return f"{warning}{response.response}\n\n**מקורות:**\n{format_sources(response)}"
    return f"{response.response}\n\n**מקורות:**\n{format_sources(response)}"

demo = gr.ChatInterface(
    fn=chat,
    title="🔎 מה הולך פה? - שאלות על התיעוד של כלי ה-AI",
    description="שאלות על קבצי ה-md של Claude Code ו-Kiro",
    examples=[
        "איך מתקינים ומריצים את המערכת?",
        "מה הצבע העיקרי שנבחר לעיצוב?",
        "אילו הנחיות קיימות לגבי RTL?",
        "איזה רכיב הוגדר כרגיש במיוחד?",
    ],
)

if __name__ == "__main__":
    demo.launch()