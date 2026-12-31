from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages ## This it reducer concept


load_dotenv()


MODEL_NAME = "qwen3:1.7b"

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
)

class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):

   #take user query from state
    messages = state['messages']
    # send to llm
    response = llm.invoke(messages)
    # response store state
    return {'messages': [response]}

checkpoint = MemorySaver() ## This is for Temporary storage

graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)


chatbot = graph.compile(checkpointer=checkpoint)

# thread_id = "1"
# config = {'configurable': {'thread_id': thread_id}}


# while True:
#     user_message = input("Type here: ")

#     print("User: ", user_message)

#     if user_message.strip().lower() in ['exit', 'quit', 'bye']:
#         break
    
#     response = chatbot.invoke({'messages': [HumanMessage(user_message)]}, config=config)

#     print("AI: ",response['messages'][-1].content)
