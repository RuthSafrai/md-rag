"""Chat UI (Gradio). Every question runs through DocsQAWorkflow
(Stage B: validations + retry, Stage C: Router to the structured data)."""
import gradio as gr

from query_workflow import build_workflow, format_result

workflow = build_workflow()   # built once; every run gets its own Context (State)


async def chat(message: str, history) -> str:
    try:
        result = await workflow.run(question=message)
    except Exception as e:
        print(f"[error] {type(e).__name__}: {e}")   # full details go to the terminal
        return "⚠️ אירעה שגיאה בפנייה לשירות. נסי שוב בעוד רגע."
    return format_result(result)


demo = gr.ChatInterface(
    fn=chat,
    title="🔎 מה הולך פה? - שאלות על התיעוד של כלי ה-AI",
    description="שאלות על קבצי ה-md של Claude Code, Kiro ותיעוד הפרויקט",
    examples=[
        "איך מתקינים ומריצים את המערכת?",
        "מה הצבע העיקרי שנבחר לעיצוב?",
        "אילו הנחיות קיימות לגבי RTL?",
        "אילו פיצ'רים נוספו לפרויקט?",
        "תן לי רשימה של כל ההחלטות הטכניות שהתקבלו בפרויקט",
        "מה ההנחיה העדכנית לגבי שימוש ב-RTL בממשק?",
        "אילו דברים סומנו כרגישים / לא לגעת בשבוע האחרון?",
    ],
)

if __name__ == "__main__":
    demo.launch()