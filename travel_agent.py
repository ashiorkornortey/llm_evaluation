from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import Annotated
from typing_extensions import TypedDict

# Create the LLM
llm = ChatAnthropic(model="claude-sonnet-4-20250514")

# Define the agent state
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Step 1: Research destinations
def research(state: State):
    response = llm.invoke([
        ("system", "You are a travel research assistant. Suggest 3 summer destinations based on the user's request. For each, give a one-line reason why."),
        *state["messages"]
    ])
    return {"messages": [response]}

# Step 2: Build itinerary
def plan(state: State):
    response = llm.invoke([
        ("system", "You are a travel planner. Based on the destinations just suggested, pick the best one and create a simple 3-day itinerary."),
        *state["messages"]
    ])
    return {"messages": [response]}

# Build the graph
graph = StateGraph(State)
graph.add_node("research", research)
graph.add_node("plan", plan)
graph.add_edge(START, "research")
graph.add_edge("research", "plan")
graph.add_edge("plan", END)

app = graph.compile()

# Run the agent
result = app.invoke({
    "messages": [("user", "I want a summer beach holiday in Europe, budget friendly")]
})

print(result["messages"][-1].content)
