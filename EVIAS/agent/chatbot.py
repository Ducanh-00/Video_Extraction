from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
# pyrefly: ignore [missing-import]
from agent.tools import get_total_event_count, get_unique_people_count, search_events_by_description

def get_agent():
    """Returns the initialized LangGraph agent executor."""
    # 1. Initialize Local LLM via Ollama
    llm = ChatOllama(model="llama3.1", temperature=0)

    # 2. List of tools the AI is allowed to use
    tools = [get_total_event_count, get_unique_people_count, search_events_by_description]

    # 3. Define System Prompt to enforce tool usage
    system_prompt = """You are an AI assistant for the EVIAS video surveillance system. 
    You MUST ALWAYS use the provided tools to answer the user's questions. 
    DO NOT guess the answer.
    - If user asks about "total events", "how many events", use: get_total_event_count
    - If user asks about "unique people", "how many different people", use: get_unique_people_count
    - If user asks to find or search for something, use: search_events_by_description
    Always reply in English.
    """

    # 4. Initialize Agent using LangGraph
    agent_executor = create_react_agent(llm, tools)
    return agent_executor, system_prompt

def start_chatbot():
    agent_executor, system_prompt = get_agent()

    print("\n[*] EVIAS AI Agent is ready! (Type 'exit' to quit)")
    while True:
        user_input = input("You ask: ")
        if user_input.lower() in ['exit', 'quit']:
            break
        
        # 5. Invoke Agent and pass System Prompt directly
        response = agent_executor.invoke({
            "messages": [
                ("system", system_prompt),
                ("user", user_input)
            ]
        })
        
        # The agent's final response is the last message
        print(f"\nAI Answer: {response['messages'][-1].content}\n")

if __name__ == "__main__":
    start_chatbot()
