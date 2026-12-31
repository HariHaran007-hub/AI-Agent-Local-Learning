import streamlit as st
from agentic_chatbot_backend import chatbot
from langchain_core.messages import HumanMessage

st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 LangGraph Chatbot")

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "1"

if "messages" not in st.session_state:
    st.session_state.messages = []

# LangGraph configuration
config = {
    "configurable": {
        "thread_id": st.session_state.thread_id
    }
}

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
user_input = st.chat_input("Ask me anything...")

if user_input:

    # Save and display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            # Collect streamed chunks
            response_chunks = []

            def stream_response():

                for message_chunk, metadata in chatbot.stream(
                    {
                        "messages": [
                            HumanMessage(content=user_input)
                        ]
                    },
                    config=config,
                    stream_mode="messages"
                ):

                    # Extract text content
                    if message_chunk.content:
                        if isinstance(message_chunk.content, str):
                            response_chunks.append(message_chunk.content)
                            yield message_chunk.content

            # Stream response to Streamlit
            st.write_stream(stream_response())

            # Combine all streamed chunks
            ai_response = "".join(response_chunks)

    # Save assistant response in session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_response
    })