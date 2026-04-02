import logging
from langchain_core.prompts import ChatPromptTemplate
from src.config import llm
from src.state import State

logger = logging.getLogger(__name__)

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI Assistant. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def generate(state: State) -> State:
    out = (answer_prompt | llm).invoke(
        {
            "question": state["question"],
            "context":  state["refined_context"],
        }
    )
    logger.info("Answer generated (%d chars)", len(out.content))
    return {"answer": out.content}
