import streamlit as st
from local_llm import generate_reply

st.set_page_config(page_title="local Phi3 Chatbot", layout="wide")
st.title("Local Phi-3 Mini chatbot (4bit, GTX 1660 Ti)")

if "history" not in st.session_state:
    st.session_state.history=[]   #list of (user, assistant)

#show past conversations

for user_msg, bot_msg in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(user_msg)

    with st.chat_message("assistant"):
        st.markdown(bot_msg)

if prompt :=st.chat_input("Type your message..."):
    #show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    #Generate reply
    with st.chat_message("assistant"):
        with st.spinner("Thinking....."):
            reply=generate_reply(st.session_state.history,prompt)
            st.markdown(reply)

    #save to history
    st.session_state.history.append((prompt,reply))