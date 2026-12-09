from dotenv import load_dotenv

from parking_chatbot.agent import build_llm, create_history, run_turn


def main() -> None:
    load_dotenv()

    llm = build_llm()
    history = create_history()

    print("Parking Chatbot ready. Type 'exit' or 'quit' to stop.\n")

    try:
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("exit", "quit"):
                break
            if not user_input:
                continue

            reply = run_turn(history, user_input, llm)
            print(f"AI: {reply}\n")
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
