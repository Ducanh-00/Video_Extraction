# pyrefly: ignore [missing-import]
import streamlit as st
from agent.chatbot import get_agent
from database.postgres_db import SessionLocal, VideoEvent
from sqlalchemy import func, distinct

# Configure the Streamlit page
st.set_page_config(page_title="EVIAS Dashboard", page_icon="🕵️", layout="wide")

# Sidebar for System Stats
st.sidebar.title("📊 System Overview")
st.sidebar.markdown("Real-time statistics from the PostgreSQL database.")

def fetch_dashboard_stats():
    session = SessionLocal()
    try:
        total_events = session.query(func.count(VideoEvent.id)).scalar()
        unique_people = session.query(func.count(distinct(VideoEvent.track_id))).filter(VideoEvent.track_id != -1).scalar()
        return total_events, unique_people
    except Exception as e:
        return 0, 0
    finally:
        session.close()

total_ev, unique_p = fetch_dashboard_stats()

st.sidebar.metric(label="Total Detections", value=total_ev)
st.sidebar.metric(label="Unique Pedestrians", value=unique_p)
st.sidebar.markdown("---")
st.sidebar.info("Tip: Run `main_producer.py` in the background to feed new data into the system.")

# Main Chat Interface
st.title("🕵️ EVIAS: AI Video Surveillance Assistant")
st.markdown("Ask the AI about the events recorded in the database. E.g. *'How many unique people are there?'* or *'Search for pedestrians'*.")

# Initialize the Agent
if "agent_executor" not in st.session_state:
    with st.spinner("Initializing Local Llama 3.1 Agent..."):
        st.session_state.agent_executor, st.session_state.system_prompt = get_agent()

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask EVIAS Agent..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Prepare messages for LangGraph (System prompt + History + New User Message)
    agent_messages = [("system", st.session_state.system_prompt)]
    for msg in st.session_state.messages:
        agent_messages.append((msg["role"], msg["content"]))

    # Call the Agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking & Querying Database..."):
            try:
                response = st.session_state.agent_executor.invoke({"messages": agent_messages})
                ai_reply = response['messages'][-1].content
                st.markdown(ai_reply)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": ai_reply})
            except Exception as e:
                st.error(f"Error calling agent: {e}")
