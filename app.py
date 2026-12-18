        st.markdown("#### ✅ Action items")
        st.write(result["action_items"])
    with col2:
        st.markdown("#### 🔑 Key decisions")
        st.write(result["key_decisions"])
    with col3:
        st.markdown("#### ❓ Open questions")
        st.write(result["open_questions"])

    st.divider()
    st.subheader("💬 Chat with your content")
    st.caption("Ask questions about the transcript, summary, or discussion.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a question about your video or audio...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = ask_question(result["rag_chain"], prompt)
                except Exception as error:
                    answer = f"I couldn't answer that question: {error}"
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.chat_history and st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.rerun()
else:
    st.info("👈 Choose a YouTube URL or upload an audio/video file from the sidebar, select the language, and click **Analyse** to get started.")
