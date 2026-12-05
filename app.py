import sys
import uuid
from dotenv import load_dotenv()
from employ_law_agent.graph import build_agent, initial_state, get_citations

def _ask(agent, question: str) -> None:
    result = agent.invoke(initial_state(question),
                          #generate unique, random session ID for each question
                          #so InMemorySaver does not mix up states across diff questions
                          {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}},)

    print(f"\nStatus: {result['status']} | Path: {' -> '.join(result['path'])}")
    print(f"Citations: {get_citations(result['answer'])}\n")
    print(result["answer"])

def main():
    load_dotenv()
    agent = build_agent()

    if len(sys.argv) > 1:
        _ask(agent, " ".join(sys.argv[1:]))
        return

    while True:
        q = input("\n Ask an Employment Act 1955 question (or 'q' to quit): ").strip()
        if not q or q.lower() == "q":
            break
        _ask(agent, q)

if __name__ == "__main__":
    main()