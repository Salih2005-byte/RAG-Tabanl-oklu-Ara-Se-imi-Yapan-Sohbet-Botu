"""
Programın giriş noktası.
Önce iki bilgi tabanını (history, AI) indeksler, sonra kullanıcıyla
tool-chaining destekli bir sohbet döngüsü başlatır.
"""

from chatbot import chat, NEBIUS_API_KEY
from rag import build_index

COLLECTION_FILES = {
    "collection_1": "history.txt",
    "collection_2": "artificial_intelligence.txt",
}


def main():
    for collection_name, file_path in COLLECTION_FILES.items():
        try:
            build_index(collection_name, file_path, NEBIUS_API_KEY)
        except Exception as e:
            print(f"Failed to index '{collection_name}': {e}\n")

    print("\nChatbot ready. Type 'quit' to exit.\n")

    history = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        history.append({"role": "user", "content": user_input})

        try:
            response, history = chat(history)
            print(f"Bot: {response}\n")
        except Exception as e:
            print(f"[ERROR] Something went wrong: {e}\n")


if __name__ == "__main__":
    main()