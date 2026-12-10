import os

# Silence noisy C++ gRPC/Milvus Lite keepalive logs before pymilvus initializes
os.environ.setdefault("GRPC_VERBOSITY", "NONE")
os.environ.setdefault("GLOG_minloglevel", "3")

import uuid

from dotenv import load_dotenv

from parking_chatbot.graph import build_parking_graph, run_graph_turn


def main() -> None:
    load_dotenv()

    graph = build_parking_graph()
    thread_id = str(uuid.uuid4())

    print("Parking Chatbot (LangGraph pipeline) ready. Type 'exit' or 'quit' to stop.\n")

    try:
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("exit", "quit"):
                break
            if not user_input:
                continue

            result = run_graph_turn(graph, user_input, thread_id=thread_id)
            print(f"AI: {result['reply']}\n")
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
