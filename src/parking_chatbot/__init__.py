from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    history: list[BaseMessage] = [SystemMessage(content="You are a helpful assistant.")]

    try:
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("exit", "quit"):
                break
            if not user_input:
                continue

            history.append(HumanMessage(content=user_input))
            response = llm.invoke(history)
            history.append(response)

            print(f"AI: {response.content}\n")
    except (KeyboardInterrupt, EOFError):
        print()
