"""
Chatbot Katmanı — LLM ile iki farklı RAG tool'u (search_history, search_ai)
arasındaki tool chaining mantığını yönetir.
"""

import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from rag import retrieve

load_dotenv()

NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY")
MODEL = "Qwen/Qwen3-32B"

client = OpenAI(
    base_url="https://api.tokenfactory.nebius.com/v1/",
    api_key=NEBIUS_API_KEY,
)

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant with access to two knowledge bases: one about world history and one about artificial intelligence.

When a user asks a question, follow these steps:
1. Analyze the question carefully.
2. If the question is about history, civilizations, wars, empires, or historical events, use the search_history tool.
3. If the question is about artificial intelligence, machine learning, deep learning, or AI applications, use the search_ai tool.
4. If the question is general (greetings, simple math, opinions), answer directly without calling any tool.
5. After receiving tool results, use them to generate an accurate and complete answer.

Never make up information. If the search results do not contain a relevant answer, say so honestly."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_history",
            "description": "Search the history knowledge base. Use this tool for questions about world history, ancient civilizations, empires, wars, historical figures, revolutions, and historical events from any time period.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up in the history knowledge base."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_ai",
            "description": "Search the artificial intelligence knowledge base. Use this tool for questions about AI, machine learning, deep learning, neural networks, large language models, AI ethics, and AI applications in various fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up in the AI knowledge base."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

TOOL_TO_COLLECTION = {
    "search_history": "collection_1",
    "search_ai": "collection_2",
}


def handle_tool_call(tool_name: str, query: str) -> str:
    """Tool adını ilgili ChromaDB koleksiyonuna eşleştirip retrieval yapar."""
    collection_name = TOOL_TO_COLLECTION[tool_name]
    results = retrieve(collection_name, query, NEBIUS_API_KEY)
    return "\n\n".join(results)


def chat(messages: list[dict], system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> tuple[str, list]:
    """
    Tool chaining döngüsü: modele sor -> tool istiyorsa çalıştır ve
    sonucu tekrar modele bildir -> model son cevabını verene kadar devam et.
    """
    full_messages = [{"role": "system", "content": system_prompt}] + messages

    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=full_messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        if finish_reason == "tool_calls" and message.tool_calls:
            full_messages.append(message)

            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                query = json.loads(tool_call.function.arguments)["query"]

                print(f"[Tool called: {tool_name} | Query: {query}]")
                result = handle_tool_call(tool_name, query)

                full_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
        else:
            messages.append({"role": "assistant", "content": message.content})
            return message.content, messages