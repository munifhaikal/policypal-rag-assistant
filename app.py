"""The Streamlit screen of PolicyPal (the front end). Start it from the project folder with:

    streamlit run app.py

This file and client.py only show the screen and call the API over HTTP (API_URL in .env).
The RAG, the memory, the users and the database all live in the API: nothing of them is imported here.
"""

from __future__ import annotations

import html
import textwrap
import uuid
from typing import Any, Optional

import client
import streamlit as st

st.set_page_config(page_title="PolicyPal", page_icon=":books:", layout="wide")

MAX_TURNS = 30
GUEST_FREE_QUESTIONS = 3


def _inject_chat_styles() -> None:
    """Apply chat alignment, fixed/scrollable sidebar layout, and document list styling."""
    st.html(
        textwrap.dedent(
            """
            <style>
            .policypal-brand {
                font-size: 3rem !important;
                font-weight: 700;
                line-height: 1.2;
                margin: 0 0 0.2rem 0;
                letter-spacing: -0.01em;
            }
            .policypal-chat-heading {
                font-size: 3rem !important;
                font-weight: 700;
                line-height: 1.2;
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.02em;
            }
            .policypal-chat-subtitle {
                font-size: 1.5rem !important;
                opacity: 0.72;
                margin: 0 0 0.85rem 0;
            }
            .policypal-session-box {
                display: flex;
                flex-direction: column;
                gap: 0.15rem;
                margin-bottom: 0.15rem;
                line-height: 1.3;
            }
            .policypal-session-title {
                font-weight: 600;
                font-size: 0.95rem;
            }
            .policypal-session-id {
                font-size: 0.8rem;
                opacity: 0.72;
            }
            .policypal-session-id code {
                font-size: 0.78rem;
                padding: 0.08rem 0.3rem;
                border-radius: 0.25rem;
                background: rgba(128, 128, 128, 0.16);
            }
            .policypal-session-turns {
                font-size: 0.9rem;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarContent"] {
                height: 100vh !important;
                height: 100dvh !important;
                max-height: 100dvh !important;
                display: flex !important;
                flex-direction: column !important;
                overflow: hidden !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarHeader"] {
                height: 2.25rem !important;
                min-height: 2.25rem !important;
                padding: 0.4rem 1rem 0 1rem !important;
                flex: 0 0 auto !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarUserContent"] {
                flex: 1 1 0% !important;
                min-height: 0 !important;
                display: flex !important;
                flex-direction: column !important;
                overflow: hidden !important;
                padding: 0 1rem 0.65rem 1rem !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarUserContent"] div:has(.st-key-sidebar_top):has(.st-key-sidebar_footer) {
                flex: 1 1 0% !important;
                min-height: 0 !important;
                display: flex !important;
                flex-direction: column !important;
                gap: 0.4rem !important;
                overflow: hidden !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarUserContent"] div:has(.st-key-sidebar_top):not(:has(.st-key-sidebar_footer)),
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) .st-key-sidebar_top {
                flex: 0 0 auto !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) .st-key-sidebar_top [data-testid="stVerticalBlock"],
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) .st-key-doc_list [data-testid="stVerticalBlock"],
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) .st-key-sidebar_footer [data-testid="stVerticalBlock"] {
                gap: 0.35rem !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarUserContent"] div:has(.st-key-doc_list):not(:has(.st-key-sidebar_footer)):not(:has(.st-key-sidebar_top)) {
                flex: 1 1 0% !important;
                min-height: 0 !important;
                display: flex !important;
                flex-direction: column !important;
                overflow: hidden !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) .st-key-doc_list {
                flex: 1 1 0% !important;
                min-height: 4.5rem !important;
                height: 100% !important;
                overflow-y: auto !important;
                overflow-x: hidden !important;
                padding-right: 0.25rem !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stSidebarUserContent"] div:has(.st-key-sidebar_footer):not(:has(.st-key-sidebar_top)) {
                flex: 0 0 auto !important;
                margin-top: auto !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) .st-key-sidebar_footer {
                flex: 0 0 auto !important;
                margin-top: auto !important;
                padding-top: 0.45rem !important;
                border-top: 1px solid rgba(128, 128, 128, 0.22) !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) hr {
                margin: 0.35rem 0 !important;
            }
            [data-testid="stSidebar"]:has(.st-key-sidebar_footer) [data-testid="stFileUploaderDropzone"] {
                padding: 0.4rem 0.65rem !important;
                min-height: 0 !important;
            }
            .policypal-profile-card {
                display: flex;
                align-items: center;
                gap: 0.7rem;
                padding: 0.6rem 0.75rem;
                margin: 0 0 0.45rem 0;
                border-radius: 0.75rem;
                background: rgba(128, 128, 128, 0.12);
                border: 1px solid rgba(128, 128, 128, 0.22);
            }
            .policypal-avatar {
                flex-shrink: 0;
                width: 2.2rem;
                height: 2.2rem;
                border-radius: 9999px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 700;
                font-size: 0.85rem;
                letter-spacing: 0.03em;
                background: var(--primary-color, #ff4b4b);
                color: #ffffff;
            }
            .policypal-profile-meta {
                min-width: 0;
                flex: 1;
            }
            .policypal-profile-name {
                font-weight: 600;
                font-size: 0.94rem;
                line-height: 1.25;
                color: inherit;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .policypal-profile-email {
                font-size: 0.78rem;
                line-height: 1.3;
                opacity: 0.78;
                color: inherit;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
            [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
                flex-direction: row-reverse;
                margin-left: auto;
                width: fit-content;
                max-width: 75%;
                border-radius: 1rem;
            }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
            [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
                text-align: right;
            }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
            [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
                margin-right: auto;
                max-width: 85%;
                border-radius: 1rem;
            }
            .st-key-doc_list button,
            [class*="st-key-select_doc_"] button {
                display: flex !important;
                justify-content: flex-start !important;
                align-items: flex-start !important;
                text-align: left !important;
                padding: 0.5rem 0.75rem !important;
            }
            .st-key-doc_list button div,
            [class*="st-key-select_doc_"] button div {
                width: 100% !important;
                justify-content: flex-start !important;
                align-items: flex-start !important;
                text-align: left !important;
                margin-left: 0 !important;
                margin-right: auto !important;
            }
            .st-key-doc_list button p,
            [class*="st-key-select_doc_"] button p {
                width: 100% !important;
                text-align: left !important;
                line-height: 1.3 !important;
                margin: 0 !important;
                overflow-wrap: anywhere !important;
            }
            .st-key-doc_list button small,
            [class*="st-key-select_doc_"] button small {
                font-size: 0.78rem !important;
                opacity: 0.78 !important;
                font-weight: 400 !important;
            }
            </style>
            """
        ).strip()
    )


def _user_initials(name: str) -> str:
    """Return 1-2 uppercase initials from a user's display name."""
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "U"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _new_conversation_id() -> str:
    return f"conv-{uuid.uuid4().hex[:8]}"


def _switch_document_scope(token: str, new_doc_id: Optional[int]) -> None:
    """Clear current backend conversation memory and switch the active chat scope."""
    try:
        client.delete_chat(token, st.session_state["conversation_id"])
    except client.APIError:
        pass
    st.session_state["selected_doc_id"] = new_doc_id
    st.session_state["conversation_id"] = _new_conversation_id()
    st.session_state["messages"] = []
    st.session_state["turns_in_memory"] = 0
    st.rerun()


def _new_guest_session_id() -> str:
    return f"guest-{uuid.uuid4().hex[:10]}"


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "access_token": None,
        "user_info": None,
        "guest_session_id": _new_guest_session_id(),
        "guest_messages": [],
        "guest_free_left": GUEST_FREE_QUESTIONS,
        "show_auth_dialog": False,
        "conversation_id": _new_conversation_id(),
        "selected_doc_id": None,
        "messages": [],
        "turns_in_memory": 0,
        "uploader_key": 0,
        "flash": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_flash(level: str, message: str) -> None:
    st.session_state["flash"] = {"level": level, "message": message}


def _render_flash() -> None:
    flash = st.session_state.get("flash")
    if not flash:
        return
    st.session_state["flash"] = None
    level = flash.get("level", "info")
    message = flash.get("message", "")
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)


def _reset_to_visitor() -> None:
    """Clear authenticated state and return to a fresh visitor session."""
    client.clear_user_caches()
    st.session_state["access_token"] = None
    st.session_state["user_info"] = None
    st.session_state["guest_session_id"] = _new_guest_session_id()
    st.session_state["guest_messages"] = []
    st.session_state["guest_free_left"] = GUEST_FREE_QUESTIONS
    st.session_state["show_auth_dialog"] = False
    st.session_state["conversation_id"] = _new_conversation_id()
    st.session_state["selected_doc_id"] = None
    st.session_state["messages"] = []
    st.session_state["turns_in_memory"] = 0
    st.session_state["uploader_key"] += 1


def _start_new_logged_in_session(token: str) -> None:
    """Activate an authenticated session cleanly from a bearer token."""
    client.clear_user_caches()
    user = client.get_me(token)
    st.session_state["access_token"] = token
    st.session_state["user_info"] = user
    st.session_state["show_auth_dialog"] = False
    st.session_state["conversation_id"] = _new_conversation_id()
    st.session_state["selected_doc_id"] = None
    st.session_state["messages"] = []
    st.session_state["turns_in_memory"] = 0
    st.session_state["uploader_key"] += 1


def _render_auth_forms(key_prefix: str) -> None:
    """Render Log in and Create account forms with unique widget keys."""
    tab_login, tab_register = st.tabs(["Log in", "Create account"])

    with tab_login:
        with st.form(f"{key_prefix}_login_form"):
            login_email = st.text_input("Email", key=f"{key_prefix}_login_email")
            login_password = st.text_input(
                "Password", type="password", key=f"{key_prefix}_login_password"
            )
            submitted = st.form_submit_button(
                "Log in", use_container_width=True, type="primary"
            )
        if submitted:
            try:
                token_payload = client.login(login_email.strip(), login_password)
                _start_new_logged_in_session(token_payload["access_token"])
                st.rerun()
            except client.APIError as exc:
                st.error(exc.detail)

    with tab_register:
        with st.form(f"{key_prefix}_register_form"):
            reg_name = st.text_input("Full name", key=f"{key_prefix}_reg_name")
            reg_email = st.text_input("Email", key=f"{key_prefix}_reg_email")
            reg_password = st.text_input(
                "Password",
                type="password",
                help="8 to 64 characters.",
                key=f"{key_prefix}_reg_password",
            )
            reg_password_confirm = st.text_input(
                "Repeat password",
                type="password",
                key=f"{key_prefix}_reg_password_confirm",
            )
            submitted = st.form_submit_button(
                "Create account", use_container_width=True, type="primary"
            )
        if submitted:
            if reg_password != reg_password_confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    created = client.register(
                        reg_email.strip(), reg_name.strip(), reg_password
                    )
                    st.success(
                        f"Account created for {created['name']} ({created['email']}). "
                        "Switch to the Log in tab to sign in."
                    )
                except client.APIError as exc:
                    st.error(exc.detail)


@st.dialog("Log in or Create an Account")
def _auth_dialog() -> None:
    st.write(
        "Log in or create an account to upload your own policy documents "
        "and continue chatting without the 3-question visitor limit."
    )
    _render_auth_forms("dialog")


def _render_messages(
    messages: list[dict[str, Any]], *, show_sources: bool = False
) -> None:
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if show_sources and msg["role"] == "assistant" and msg.get("sources"):
                sources = msg["sources"]
                with st.expander(f"Sources ({len(sources)})", expanded=False):
                    for idx, src in enumerate(sources, start=1):
                        source_name = src.get("source", "Document")
                        location = src.get("location", "")
                        header = f"**{idx}. {source_name}**"
                        if location:
                            header += f" — {location}"
                        st.markdown(header)
                        excerpt = src.get("text", "")
                        if excerpt:
                            st.caption(excerpt)


def _run_visitor_mode() -> None:
    with st.sidebar:
        st.header("Visitor Mode")
        st.metric("Free questions left", st.session_state["guest_free_left"])
        st.file_uploader(
            "Upload policy document (.pdf, .docx)",
            type=["pdf", "docx"],
            disabled=True,
            help="Log in or create an account to upload your own policy documents.",
        )
        st.caption("Log in to upload documents.")
        if st.button(
            "Log in / Create account", use_container_width=True, type="primary"
        ):
            st.session_state["show_auth_dialog"] = True
            st.rerun()

    st.title("PolicyPal")
    st.caption("Orchard Logistics Ltd — Policy Assistant (Visitor Mode)")
    _render_flash()

    if st.session_state["show_auth_dialog"]:
        st.session_state["show_auth_dialog"] = False
        _auth_dialog()

    if st.session_state["guest_free_left"] <= 0:
        st.info(
            "You have used all 3 free visitor questions. "
            "Log in or create an account to continue chatting and upload your own documents."
        )

    _render_messages(st.session_state["guest_messages"], show_sources=False)

    prompt = st.chat_input("Ask a question about Orchard Logistics policies...")
    if not prompt:
        return

    question = prompt.strip()
    if not question:
        st.warning("Please enter a question.")
        return

    if st.session_state["guest_free_left"] <= 0:
        st.session_state["show_auth_dialog"] = True
        st.rerun()

    with st.chat_message("user"):
        st.markdown(question)

    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp = client.send_guest_chat(
                    st.session_state["guest_session_id"], question
                )
        st.session_state["guest_messages"].append({"role": "user", "content": question})
        st.session_state["guest_messages"].append(
            {"role": "assistant", "content": resp["answer"]}
        )
        st.session_state["guest_free_left"] = resp["free_left"]
        st.rerun()
    except client.APIError as exc:
        if exc.status_code == 403:
            st.session_state["guest_free_left"] = 0
            st.session_state["show_auth_dialog"] = True
            st.rerun()
        else:
            st.error(exc.detail)


def _run_logged_in_mode() -> None:
    token: str = st.session_state["access_token"]

    try:
        user = client.get_me(token)
        docs = client.get_documents(token)
    except client.APIError as exc:
        if exc.status_code == 401:
            _reset_to_visitor()
            _set_flash("error", "Your session has expired. Please log in again.")
            st.rerun()
        st.error(exc.detail)
        return

    st.session_state["user_info"] = user
    doc_by_id = {d["document_id"]: d for d in docs}
    if st.session_state["selected_doc_id"] not in doc_by_id:
        st.session_state["selected_doc_id"] = None

    with st.sidebar:
        active_doc_id = st.session_state["selected_doc_id"]

        with st.container(key="sidebar_top"):
            st.html('<div class="policypal-brand">PolicyPal</div>')

            on_screen_turns = len(st.session_state["messages"]) // 2
            in_memory_turns = st.session_state["turns_in_memory"]
            safe_conv_id = html.escape(st.session_state["conversation_id"])
            st.html(
                textwrap.dedent(
                    f"""
                    <div class="policypal-session-box">
                        <div class="policypal-session-title">Chat session</div>
                        <div class="policypal-session-id">Conversation ID: <code>{safe_conv_id}</code></div>
                        <div class="policypal-session-turns">
                            <div><strong>On screen:</strong> {on_screen_turns} turns</div>
                            <div><strong>In memory:</strong> {in_memory_turns} turns</div>
                        </div>
                    </div>
                    """
                ).strip()
            )
            if st.button("Delete chat", use_container_width=True):
                try:
                    client.delete_chat(token, st.session_state["conversation_id"])
                except client.APIError:
                    pass
                st.session_state["messages"] = []
                st.session_state["turns_in_memory"] = 0
                st.session_state["conversation_id"] = _new_conversation_id()
                _set_flash(
                    "info", "Chat history cleared. Your documents are still saved."
                )
                st.rerun()

            st.divider()
            st.markdown("**Upload document**")
            uploaded = st.file_uploader(
                "Choose a .pdf or .docx file",
                type=["pdf", "docx"],
                key=f"doc_uploader_{st.session_state['uploader_key']}",
                label_visibility="collapsed",
            )
            if uploaded is not None:
                if st.button(
                    "Upload document", use_container_width=True, type="primary"
                ):
                    try:
                        with st.spinner(f"Uploading and indexing {uploaded.name}..."):
                            res = client.upload_document(
                                token,
                                uploaded.name,
                                uploaded.getvalue(),
                                uploaded.type,
                            )
                        st.session_state["uploader_key"] += 1
                        _set_flash(
                            "success",
                            f"Uploaded `{res['filename']}` ({res['chunks']} chunks).",
                        )
                        st.rerun()
                    except client.APIError as exc:
                        st.error(exc.detail)

            st.divider()
            st.markdown("**Your documents**")

        with st.container(key="doc_list"):
            if st.button(
                "**No document**  \n:small[Normal chat]",
                key="select_doc_none",
                type="primary" if active_doc_id is None else "secondary",
                use_container_width=True,
            ):
                if active_doc_id is not None:
                    _switch_document_scope(token, None)

            for doc in docs:
                doc_id = doc["document_id"]
                safe_name = (
                    doc["filename"]
                    .replace("\\", "\\\\")
                    .replace("_", "\\_")
                    .replace("*", "\\*")
                )
                chunks = doc["chunks"]
                chunk_label = f"{chunks} chunk" if chunks == 1 else f"{chunks} chunks"
                is_selected = active_doc_id == doc_id
                if st.button(
                    f"**{safe_name}**  \n:small[{chunk_label}]",
                    key=f"select_doc_{doc_id}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    if not is_selected:
                        _switch_document_scope(token, doc_id)

            if not docs:
                st.caption("No documents uploaded yet.")

        with st.container(key="sidebar_footer"):
            if docs:
                if st.button(
                    "Remove",
                    use_container_width=True,
                    disabled=active_doc_id not in doc_by_id,
                    help=(
                        "Select a document above to remove it."
                        if active_doc_id not in doc_by_id
                        else f"Remove {doc_by_id[active_doc_id]['filename']}"
                    ),
                ):
                    removed_doc = doc_by_id[active_doc_id]
                    try:
                        client.delete_document(token, active_doc_id)
                        try:
                            client.delete_chat(
                                token, st.session_state["conversation_id"]
                            )
                        except client.APIError:
                            pass
                        st.session_state["selected_doc_id"] = None
                        st.session_state["conversation_id"] = _new_conversation_id()
                        st.session_state["messages"] = []
                        st.session_state["turns_in_memory"] = 0
                        _set_flash("info", f"Removed `{removed_doc['filename']}`.")
                        st.rerun()
                    except client.APIError as exc:
                        st.error(exc.detail)

            safe_name = html.escape(user["name"])
            safe_email = html.escape(user["email"])
            safe_initials = html.escape(_user_initials(user["name"]))
            st.html(
                textwrap.dedent(
                    f"""
                    <div class="policypal-profile-card">
                        <div class="policypal-avatar">{safe_initials}</div>
                        <div class="policypal-profile-meta">
                            <div class="policypal-profile-name" title="{safe_name}">{safe_name}</div>
                            <div class="policypal-profile-email" title="{safe_email}">{safe_email}</div>
                        </div>
                    </div>
                    """
                ).strip()
            )
            if st.button("Log out", use_container_width=True):
                try:
                    client.delete_chat(token, st.session_state["conversation_id"])
                except client.APIError:
                    pass
                _reset_to_visitor()
                _set_flash("info", "Signed out. You are now back in Visitor Mode.")
                st.rerun()

    is_doc_chat = active_doc_id in doc_by_id
    active_scope = (
        doc_by_id[active_doc_id]["filename"]
        if is_doc_chat
        else "No document (normal chat)"
    )
    if is_doc_chat:
        st.html(
            f'<h2 class="policypal-chat-heading">Ask about {html.escape(active_scope)}</h2>'
        )
    else:
        subtitle_html = (
            '<p class="policypal-chat-subtitle">How can I help you today?</p>'
            if not st.session_state["messages"]
            else ""
        )
        st.html(
            f'<h2 class="policypal-chat-heading">Welcome, {html.escape(user["name"])}</h2>'
            f"{subtitle_html}"
        )
    _render_flash()

    if not docs:
        st.info(
            "No documents uploaded yet. Upload a .pdf or .docx in the sidebar, "
            "or chat below in normal mode without a document."
        )

    _render_messages(st.session_state["messages"], show_sources=True)

    suggestions_slot = st.empty()
    clicked_suggestion = ""
    if is_doc_chat and not st.session_state["messages"]:
        try:
            with st.spinner(f"Preparing suggested questions for {active_scope}..."):
                suggestions = client.get_document_suggestions(token, active_doc_id)
        except client.APIError:
            suggestions = []
        if suggestions:
            with suggestions_slot.container():
                st.caption("Suggested questions")
                cols = st.columns(len(suggestions))
                for idx, (col, suggestion_text) in enumerate(zip(cols, suggestions)):
                    if col.button(
                        suggestion_text,
                        key=f"doc_suggestion_{active_doc_id}_{idx}",
                        use_container_width=True,
                    ):
                        clicked_suggestion = suggestion_text

    chat_placeholder = (
        f"Ask a question about {active_scope}..."
        if is_doc_chat
        else "Ask a question (normal chat — select a document in the sidebar to search files)..."
    )
    prompt = st.chat_input(chat_placeholder)
    raw_prompt = clicked_suggestion or prompt
    if not raw_prompt:
        return

    question = raw_prompt.strip()
    if not question:
        st.warning("Please enter a question.")
        return

    suggestions_slot.empty()

    with st.chat_message("user"):
        st.markdown(question)

    spinner_text = (
        f"Searching {active_scope}..."
        if st.session_state["selected_doc_id"] in doc_by_id
        else "Thinking..."
    )
    try:
        with st.chat_message("assistant"):
            with st.spinner(spinner_text):
                resp = client.send_chat(
                    token,
                    st.session_state["conversation_id"],
                    question,
                    st.session_state["selected_doc_id"],
                )
        st.session_state["messages"].append({"role": "user", "content": question})
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": resp["answer"],
                "sources": resp.get("sources", []),
                "found": resp.get("found", False),
            }
        )
        st.session_state["messages"] = st.session_state["messages"][-(MAX_TURNS * 2) :]
        st.session_state["turns_in_memory"] = resp["turns_in_memory"]
        st.rerun()
    except client.APIError as exc:
        if exc.status_code == 401:
            _reset_to_visitor()
            _set_flash("error", "Your session has expired. Please log in again.")
            st.rerun()
        elif exc.status_code == 404:
            st.warning(exc.detail)
        else:
            st.error(exc.detail)


def main() -> None:
    _init_state()
    _inject_chat_styles()
    if st.session_state["access_token"]:
        _run_logged_in_mode()
    else:
        _run_visitor_mode()


if __name__ == "__main__":
    main()
