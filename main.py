from src.graph import app
from langchain_core.messages import HumanMessage

def main():
    print("NBA AI Agent Initialized (Type 'q' to quit)")
    print("---------------------------------------------")

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["q", "quit", "exit"]:
            print("Goodbye!")
            break

        initial_state = {"messages": [HumanMessage(content=user_input)]}
        result = app.invoke(initial_state)

        final_message = result['messages'][-1]
        print(f"AI: {final_message.content}")
        print("---------------------------------------------")

if __name__ == "__main__":
    main()