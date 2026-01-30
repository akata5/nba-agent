from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from src.state import AgentState
from src.tools.nba_stats import fetch_player_stats
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# setup llm
llm = ChatOllama(model="llama3.1", temperature=0)

# setup vector db
db_path = "data/vector_db"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
retriever = vector_db.as_retriever(search_kwargs={"k": 2})

# 3. define tools
@tool
def lookup_policy(query: str):
    """
    Consults the knowledge base (player bios, text info). 
    Use this tool for non-statistical questions like playstyle, history, or draft details.
    """
    docs = retriever.invoke(query)
    return "\n\n".join([d.page_content for d in docs])

tools = [fetch_player_stats, lookup_policy]
llm_with_tools = llm.bind_tools(tools)

def agent_node(state: AgentState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def tool_node(state: AgentState):
    last_message = state['messages'][-1]

    tool_calls = last_message.tool_calls
    results = []

    for t in tool_calls:
        print(f"Agent is using tool: {t['name']}")
        if t['name'] == 'fetch_player_stats':
            res = fetch_player_stats.invoke(t['args'])
        elif t['name'] == "lookup_policy":
            res = lookup_policy.invoke(t['args'])
        else:
            res = "Error: Tool not found."

        results.append(ToolMessage(tool_call_id=t['id'], content=str(res)))
    return {"messages": results}

def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "tools"
    return END

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)

workflow.add_edge("tools", "agent")
workflow.set_entry_point("agent")
app = workflow.compile()