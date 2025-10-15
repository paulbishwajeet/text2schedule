import os
import chromadb
import datetime
from typing import List, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sqlalchemy.orm import Session

import models

# --- System Message for the Agent ---
SYSTEM_MESSAGE = """You are a helpful assistant for booking appointments.
- You should always be friendly and professional.
- To get information from the conversation history, first use the get_relevant_history tool. Then, use the information from the tool to answer the user's question.
- Do not ask for information that has already been provided.
- You can ask clarifying questions to get the information you need to book an appointment.
"""

# --- Agent State ---
class AgentState(TypedDict):
    messages: List[BaseMessage]

# --- Vector Store (Memory) Initialization ---
client = None
vector_store = None

def _initialize_vector_store():
    """Initializes the vector store client and collection if they don't exist."""
    global client, vector_store
    if vector_store is not None:
        return

    print("Initializing vector store...")
    client = chromadb.PersistentClient(path="/app/chroma_db")

    vector_store = client.get_or_create_collection(
        name="conversation_history",
        embedding_function=chromadb.utils.embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small"
        )
    )
    print("Vector store initialized.")

# --- Tools ---
@tool
def get_relevant_history(customer_phone: str, query: str, n_results: int = 5):
    """Retrieves the most relevant past messages for a customer based on a query."""
    _initialize_vector_store() # Ensure vector store is ready
    print(f"Searching history for {customer_phone} with query: {query}")
    results = vector_store.query(
        query_texts=[query],
        n_results=n_results,
        where={"customer_phone": customer_phone}
    )
    if results and results['documents']:
        return results['documents'][0]
    return []

@tool
def check_availability(date: str, duration_minutes: int):
    """Checks for available appointment slots on a given date for a certain duration."""
    print(f"Checking availability for {date} for {duration_minutes} minutes.")
    return ["3:00 PM", "4:00 PM", "5:00 PM"]

@tool
def book_appointment(customer_phone: str, time: str, service: str):
    """Books an appointment for a customer at a specific time for a given service."""
    print(f"Booking appointment for {customer_phone} at {time} for {service}.")
    return "Appointment booked successfully!"

tools = [get_relevant_history, check_availability, book_appointment]
tools_by_name = {tool.name: tool for tool in tools}

# --- Graph Definition ---
model = ChatOpenAI(temperature=0).bind_tools(tools)

def call_model(state):
    messages = state["messages"]
    # Clean up messages before sending to OpenAI
    cleaned_messages = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            cleaned_messages.append(HumanMessage(content=msg.content))
        elif isinstance(msg, AIMessage):
            # Preserve tool_calls if they exist
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                cleaned_messages.append(AIMessage(content=msg.content, tool_calls=msg.tool_calls))
            else:
                cleaned_messages.append(AIMessage(content=msg.content))
        elif isinstance(msg, ToolMessage):
            cleaned_messages.append(ToolMessage(content=msg.content, tool_call_id=msg.tool_call_id))
        else:
            cleaned_messages.append(msg) # Fallback for other message types

    print("Messages sent to OpenAI model (cleaned):", cleaned_messages) # Debugging print statement
    response = model.invoke(cleaned_messages)
    return {"messages": messages + [response]} # Append, don't replace

def call_tool(state):
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls
    
    tool_outputs = []
    for tool_call in tool_calls:
        tool_name = tool_call['name']
        tool_args = tool_call['args']
        tool_call_id = tool_call['id']
        
        if tool_name in tools_by_name:
            tool_function = tools_by_name[tool_name]
            output = tool_function.invoke(tool_args)
            tool_outputs.append(ToolMessage(content=str(output), tool_call_id=tool_call_id))
        else:
            tool_outputs.append(ToolMessage(content=f"Tool {tool_name} not found.", tool_call_id=tool_call_id))
            
    return {"messages": state["messages"] + tool_outputs}


def should_continue(state):
    last_message = state["messages"][-1]
    if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
        return "end"
    else:
        return "continue"

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("action", call_tool)
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "action",
        "end": END,
    },
)
workflow.add_edge('action', 'agent')
app_graph = workflow.compile()

# --- Agent Entrypoint ---
def run_agent_and_get_history(message: str, db: Session, customer_phone: str) -> tuple[str, list[BaseMessage]]:
    """Runs the agent graph and returns the response and the full conversation history."""
    # 1. Get full conversation history from DB
    full_history_messages = get_conversation_messages(customer_phone, db)

    # 2. Prepend the system message
    messages = [SystemMessage(content=SYSTEM_MESSAGE)] + full_history_messages

    # 3. Append current user message
    messages.append(HumanMessage(content=message))

    # 4. Invoke the graph
    result = app_graph.invoke({"messages": messages})
    
    # 5. Get the final response from the agent
    response_message = result["messages"][-1].content

    # 6. Save the new messages from this run to the database
    # We only save the human message and the final AI response
    add_message_to_history(customer_phone, f"Customer: {message}", db)
    add_message_to_history(customer_phone, f"Bot: {response_message}", db)

    return response_message, messages


# --- DB Functions ---
def get_or_create_customer(phone_number: str, db: Session):
    customer = db.query(models.Customer).filter(models.Customer.phone_number == phone_number).first()
    if not customer:
        customer = models.Customer(phone_number=phone_number)
        db.add(customer)
        db.commit()
        db.refresh(customer)
    return customer

def add_message_to_history(customer_phone: str, message: str, db: Session):
    """Adds a message to PostgreSQL and the Chroma vector store."""
    _initialize_vector_store() # Ensure vector store is ready

    customer = get_or_create_customer(customer_phone, db)
    db_message = models.ConversationHistory(customer_id=customer.id, message=message)
    db.add(db_message)
    db.commit()
    db.refresh(db_message)

    # Add to ChromaDB vector store
    vector_store.add(
        ids=[str(db_message.id)],
        documents=[message],
        metadatas=[{"customer_phone": customer_phone, "timestamp": db_message.timestamp.isoformat()}],
    )
    print(f"Added message for {customer_phone} to DB and Vector Store.")

def get_conversation_messages(customer_phone: str, db: Session) -> List[BaseMessage]:
    customer = get_or_create_customer(customer_phone, db)
    history_records = db.query(models.ConversationHistory).filter(models.ConversationHistory.customer_id == customer.id).order_by(models.ConversationHistory.timestamp).all()
    
    messages = []
    for record in history_records:
        if record.message.startswith("Customer:"):
            messages.append(HumanMessage(content=record.message.replace("Customer: ", "")))
        elif record.message.startswith("Bot:"):
            # Need to parse tool calls if they were stored
            if "(Tool Calls:" in record.message:
                content_part = record.message.split("(Tool Calls:")[0].replace("Bot: ", "").strip()
                tool_calls_str = record.message.split("(Tool Calls:")[1].replace(")", "").strip()
                # This is a simplistic reconstruction. A proper solution would store tool_calls as JSON.
                # For now, we'll just pass the content and hope the LLM can handle it.
                messages.append(AIMessage(content=content_part))
            else:
                messages.append(AIMessage(content=record.message.replace("Bot: ", "")))
        elif record.message.startswith("Tool:"):
            messages.append(ToolMessage(content=record.message.replace("Tool: ", "")))
    return messages
