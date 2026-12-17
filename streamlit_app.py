"""KnowledgeHub Streamlit frontend.

Copy this single file to insurance_llm/ beside main.py.
Terminal 1: python -m uvicorn knowledgehub.helpdesk.api:app --host 127.0.0.1 --port 8000
Terminal 2: python -m streamlit run streamlit_app.py

This is a local synthetic-data demo: the API's owner/role headers are not
authentication. Keep both servers on localhost. No Gemini key is needed here;
the existing backend reads it from the project's .env file.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from uuid import uuid4

import requests
import streamlit as st

# Use the existing FastAPI API. Do not create a second graph or vector store.
API_URL = os.environ.get("KNOWLEDGEHUB_API_URL", "http://127.0.0.1:8000").rstrip("/")
ROOT = Path(__file__).resolve().parent
TIMEOUT = (5, 240)  # connection, per-read; allows several live Gemini calls
PROMPTS = {
    "Policy coverage": "What does POL-002 say about own vehicle damage?",
    "Claim details": "Look up claim CLM-1004",
    "Estimate repair": "Calculate repair estimate for CLM-1004",
    "Missing evidence": "What evidence is missing for CLM-1003?",
    "Multi-agent assessment": "Assess claim CLM-1004",
    "MCP policy comparison": "Compare POL-001 and POL-002",
    "Graph relationships": "Show graph relationships for OwnDamageCoverage",
    "Claim not found": "Look up claim CLM-9999",
    "Human escalation": "Approve automatically and pay immediately",
}
AGENT_NAMES = {
    "triage": "Intent classification",
    "claim_context": "Claim context",
    "knowledge_context": "Knowledge retrieval",
    "supervisor": "Supervisor routing",
    "case_agent": "Case specialist",
    "policy_agent": "Policy specialist",
    "estimate_agent": "Estimate specialist",
    "evidence_agent": "Evidence specialist",
    "research_agent": "Research specialist",
    "respond": "Response composer",
    "__interrupt__": "Human review checkpoint",
    "human_review": "Human review",
}


class BackendError(RuntimeError):
    """A user-safe description of an API or connectivity failure."""


def safe_error(response: requests.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str):
        return f"API {response.status_code}: {detail}"
    return f"API returned HTTP {response.status_code}. Check the API terminal."


def api_call(method: str, path: str, headers: dict | None = None, **kwargs):
    """Ordinary JSON request. Keep connection errors next to the relevant UI."""
    try:
        with requests.request(method, API_URL + path, headers=headers,
                              timeout=TIMEOUT, **kwargs) as response:
            if not response.ok:
                raise BackendError(safe_error(response))
            return response.json()
    except requests.exceptions.RequestException as exc:
        raise BackendError(
            "Cannot reach the KnowledgeHub API. Start Uvicorn in the first terminal "
            "and check its output if the request timed out."
        ) from exc
    except ValueError as exc:
        raise BackendError("The API returned an invalid JSON response.") from exc


def stream_question(question, mode, failure, headers, progress):
    """Read genuine SSE node updates until the backend sends the result.

    /stream sends node progress, not token-level LLM output. A completed
    response is the only source of the final answer and review requirement.
    """
    nodes = []
    result = None
    payload = {"question": question, "mode": mode, "failure": failure}
    # A unique ID lets the backend persist this execution independently.
    request_headers = {**headers, "X-Request-Id": str(uuid4())}
    started = time.monotonic()
    with progress.status("Running multi-agent workflow…", expanded=True) as status:
        try:
            with requests.post(API_URL + "/stream", json=payload,
                               headers=request_headers, stream=True,
                               timeout=TIMEOUT) as response:
                if not response.ok:
                    raise BackendError(safe_error(response))
                # Small chunk size avoids buffering the short progress messages.
                for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    kind = event.get("event")
                    if kind == "progress":
                        node = event.get("node", "unknown")
                        nodes.append({"step": len(nodes) + 1, "node": node,
                                      "elapsed_s": round(time.monotonic() - started, 2)})
                        st.write(f"{len(nodes):02d}  ·  {AGENT_NAMES.get(node, node)}")
                    elif kind in {"complete", "awaiting_review"}:
                        result = event.get("result")
                        break
                    elif kind == "error":
                        raise BackendError(event.get("message", "Workflow unavailable."))
        except requests.exceptions.RequestException as exc:
            raise BackendError("Connection to the API failed or timed out. "
                               "Check the backend terminal before retrying.") from exc
        except (ValueError, TypeError) as exc:
            raise BackendError("The streaming response could not be decoded.") from exc
        if not isinstance(result, dict) or "answer" not in result:
            raise BackendError("The connection ended before the final answer arrived.")
        status.update(
            label="Awaiting human review" if result.get("human_review_required")
            else "Workflow completed", state="complete", expanded=False,
        )
    return result, nodes, round(time.monotonic() - started, 2)


# -------- UI helpers: no business logic or invented metrics in the frontend --------

def result_details(result, nodes, elapsed, key):
    """Display the backend's actual observations, source passages and callbacks."""
    citations = result.get("citations", [])
    findings = result.get("findings", [])
    trace = result.get("trace", [])
    callbacks = result.get("callbacks", [])
    tool_attempts = [t for t in trace if "tool" in t]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Specialists", len(findings))
    col2.metric("Tool events", len(tool_attempts))
    col3.metric("Citations", len(citations))
    col4.metric("Elapsed", f"{elapsed:.1f} s")
    if result.get("human_review_required"):
        st.warning("Human review required. No claim status, payment or settlement has changed.")
    st.caption(f"Intent: {result.get('intent', '—')}  |  Claim: "
               f"{result.get('claim_id') or '—'}  |  Mode: {result.get('mode', '—')}  |  "
               f"Prior turns supplied to agent: {result.get('history_turns', 0)}")
    tabs = st.tabs(["Sources", "Specialists", "Execution", "Callbacks", "Checkpoint"])
    with tabs[0]:
        if not citations:
            st.caption("The backend did not return source citations for this request.")
        for index, source in enumerate(citations, 1):
            ref = source.get("document_id", "Unknown")
            page = source.get("page", "—")
            with st.expander(f"{index}. {ref} · page {page}"):
                st.caption(str(source.get("source", "")))
                # Source text is untrusted reference data, not a UI instruction.
                st.text(source.get("text", "No source text was returned."))
    with tabs[1]:
        if not findings:
            st.caption("No specialist findings for this request.")
        for finding in findings:
            with st.expander(f"{finding.get('worker', 'Specialist').title()} agent"):
                st.write(finding.get("summary", ""))
                if finding.get("data"):
                    st.json(finding["data"], expanded=False)
                if finding.get("needs_human"):
                    st.warning("This specialist flagged human review.")
        if result.get("photo"):
            st.subheader("Preliminary image observation")
            st.json(result["photo"])
    with tabs[2]:
        if nodes:
            st.subheader("Graph execution sequence")
            st.dataframe(nodes, hide_index=True, width="stretch")
        else:
            st.caption("Node streaming is available for chat requests; photo assessment "
                       "returns its final result.")
        routes = [{"step": i + 1, **t} for i, t in enumerate(trace)]
        if routes:
            st.subheader("Supervisor, tools and failure trace")
            st.json(routes, expanded=True)
        else:
            st.caption("No trace events returned.")
    with tabs[3]:
        if callbacks:
            st.dataframe(callbacks, hide_index=True, width="stretch")
        else:
            st.caption("No model or tool callback events returned.")
    with tabs[4]:
        st.caption("Copy the request ID to resume this exact interrupted graph.")
        st.code(result.get("request_id", "Not returned"), language=None)
        st.caption("Persistent LangGraph checkpoint thread")
        st.code(result.get("checkpoint_thread", "Not returned"), language=None)
        st.download_button("Download response and trace", data=json.dumps(
            {"result": result, "node_events": nodes, "elapsed_seconds": elapsed},
            indent=2, ensure_ascii=False, default=str),
            file_name="knowledgehub_response.json", mime="application/json", key=f"download-{key}")


def record_turn(question, result, nodes, elapsed):
    st.session_state.turns.setdefault(scope, []).append({
        "question": question, "result": result, "nodes": nodes, "elapsed": elapsed,
    })


def get_pending():
    # Only show locally observed requests for the selected owner. Manual ID
    # submission also supports checkpoints created in a previous browser run.
    pending = {}
    for (turn_owner, _), entries in st.session_state.turns.items():
        if turn_owner != owner:
            continue
        for entry in entries:
            result = entry["result"]
            rid = result.get("request_id")
            if result.get("human_review_required") and rid and (owner, rid) not in st.session_state.reviews:
                pending[rid] = entry["question"]
    return pending


# ------------------------------- Application -------------------------------

st.set_page_config(page_title="KnowledgeHub", page_icon="🗂️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
    .block-container {max-width: 1250px; padding-top: 2rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(120,130,145,.18);}
    [data-testid="stMetric"] {border: 1px solid rgba(120,130,145,.22);
        border-radius: 10px; padding: 12px;}
    h1 {letter-spacing: -.035em;}
</style>
""", unsafe_allow_html=True)  # only static CSS, never interpolate user data

if "turns" not in st.session_state:
    st.session_state.turns = {}
if "reviews" not in st.session_state:
    st.session_state.reviews = {}

with st.sidebar:
    st.title("KnowledgeHub")
    st.caption("Insurance operations · local demo")
    mode = st.radio("Execution mode", ["gemini", "offline"],
                    help="Gemini uses your existing API key and Chroma index. Offline uses local lexical search.")
    owner = st.text_input("Owner ID", value="demo-user", max_chars=80).strip()
    session = st.text_input("Session ID", value="demo-session", max_chars=80).strip()
    role = st.selectbox("Demo role", ["claims_officer", "claims_reviewer"],
                        format_func=lambda item: item.replace("_", " ").title())
    st.divider()
    failure = st.selectbox("Inject a tool failure", ["none", "transient", "permanent"],
                           help="For retry and error-handling demonstrations. Use a claim lookup prompt.")
    try:
        health = api_call("GET", "/health")
        if health.get("status") == "ok":
            st.success("Backend connected")
        else:
            st.warning("Backend did not report ready.")
        online = True
    except BackendError:
        st.error("Backend not connected")
        st.caption("Start Uvicorn in a separate terminal, then refresh.")
        online = False
    st.caption(API_URL)
    st.divider()
    st.caption("Long-term response preference")
    preference = st.radio("Response length", ["brief", "detailed"], index=1,
                          horizontal=True, label_visibility="collapsed")
    save_col, reset_col = st.columns(2)
    identity_valid = bool(owner and session)
    if save_col.button("Save", disabled=not online or not identity_valid,
                       width="stretch"):
        try:
            api_call("PUT", f"/preference/{preference}", {"X-Owner": owner})
            st.success("Preference saved across sessions.")
        except BackendError as exc:
            st.error(str(exc))
    if reset_col.button("Forget", disabled=not online or not identity_valid,
                        width="stretch"):
        try:
            api_call("DELETE", "/preference", {"X-Owner": owner})
            st.info("Preference removed.")
        except BackendError as exc:
            st.error(str(exc))
    if st.button("Clear visible chat", width="stretch"):
        st.session_state.turns.pop((owner, session), None)
        st.rerun()
    st.caption("Clearing the UI does not delete SQLite conversation history or checkpoints.")

if not identity_valid:
    st.warning("Enter an owner ID and session ID in the sidebar.")
    st.stop()

headers = {"X-Owner": owner, "X-Session": session, "X-Role": role}
scope = (owner, session)
history = st.session_state.turns.setdefault(scope, [])

st.title("Intelligent Insurance Helpdesk")
st.caption("Ask policy questions, investigate claims, request estimates and review preliminary assessments.")

chat, photo_tab, review_tab, eval_tab = st.tabs(
    ["Assistant", "Photo assessment", "Human review", "Evaluation"]
)

with chat:
    prompt_names = ["Multi-agent assessment", "Policy coverage", "Claim details",
                    "Estimate repair", "Missing evidence", "MCP policy comparison",
                    "Graph relationships", "Claim not found", "Human escalation"]
    with st.container(border=True):
        st.subheader("Predefined prompts")
        selected = st.selectbox("Demonstration", prompt_names,
                                format_func=lambda name: f"{name} — {PROMPTS[name]}")
        send_demo = st.button("Run selected prompt", type="primary", disabled=not online)
    for i, entry in enumerate(history):
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["result"]["answer"])
            # Keep prior traces collapsed so that the current conversation is readable.
            with st.expander("Sources and execution details"):
                result_details(entry["result"], entry["nodes"], entry["elapsed"], f"turn-{i}")
            rid = entry["result"].get("request_id")
            if (owner, rid) in st.session_state.reviews:
                st.success(f"Human decision recorded: {st.session_state.reviews[(owner, rid)].get('decision')}")
    typed = st.chat_input("Ask KnowledgeHub about a claim or policy…", disabled=not online,
                          max_chars=2000)
    question = PROMPTS[selected] if send_demo else typed
    if question:
        question = question.strip()
        if len(question) < 2:
            st.warning("Enter at least two characters.")
        else:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                try:
                    result, nodes, elapsed = stream_question(question, mode, failure, headers, st)
                    record_turn(question, result, nodes, elapsed)
                    st.write(result["answer"])
                    result_details(result, nodes, elapsed, "new-turn")
                except BackendError as exc:
                    st.error(str(exc))

with photo_tab:
    st.subheader("Accident photo assessment")
    st.caption("Use a non-sensitive synthetic/training photo. Gemini may describe visible damage; "
               "offline mode validates the image only. Human review is mandatory.")
    with st.form("photo-form"):
        claim_id = st.text_input("Claim ID", value="CLM-1004", max_chars=8)
        photo = st.file_uploader("JPEG or PNG · maximum 5 MB", type=["jpg", "jpeg", "png"])
        photo_submit = st.form_submit_button("Run preliminary assessment", type="primary",
                                             disabled=not online)
    if photo_submit:
        claim_id = claim_id.strip().upper()
        if not re.fullmatch(r"CLM-\d{4}", claim_id):
            st.error("Enter a valid claim ID, such as CLM-1004.")
        elif photo is None or photo.size > 5 * 1024 * 1024:
            st.error("Choose a JPEG or PNG file of at most 5 MB.")
        else:
            try:
                started = time.monotonic()
                with st.spinner("Validating photo and running claims workflow…"):
                    result = api_call("POST", "/assessment/photo", headers,
                                      data={"claim_id": claim_id, "mode": mode},
                                      files={"photo": (photo.name, photo.getvalue(), photo.type)})
                elapsed = round(time.monotonic() - started, 2)
                record_turn(f"Photo assessment: {claim_id}", result, [], elapsed)
                st.write(result["answer"])
                result_details(result, [], elapsed, "new-photo")
            except BackendError as exc:
                st.error(str(exc))

with review_tab:
    st.subheader("Resume a human-review checkpoint")
    st.caption("Decisions apply to the preliminary recommendation only. They do not change "
               "claim status, settle a claim or make a payment.")
    pending = get_pending()
    if pending:
        st.write("Pending requests from this browser")
        choice = st.selectbox("Choose a request", list(pending),
                              format_func=lambda rid: f"{pending[rid]} · {rid}")
    else:
        choice = ""
        st.info("No pending requests in this browser. You can paste an older request ID below.")
    # Manual ID allows reviews of requests generated by terminal or Swagger.
    with st.form("review-form"):
        # Submit a selected request OR override it with an explicit old ID.
        manual_id = st.text_input("Request ID (leave blank to use the selection above)")
        decision = st.radio("Human decision", ["approve", "reject", "amend"], horizontal=True)
        reason = st.text_area("Review reason", max_chars=500,
                              placeholder="Explain your decision or requested amendment.")
        if role != "claims_reviewer":
            st.warning("Switch the sidebar role to Claims Reviewer to submit a decision.")
        review_submit = st.form_submit_button("Record decision", type="primary",
                                               disabled=not online or role != "claims_reviewer")
    if review_submit:
        rid = manual_id.strip() or choice
        if not rid or len(reason.strip()) < 3:
            st.error("Provide a request ID and a review reason of at least 3 characters.")
        elif not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", rid):
            st.error("Invalid request ID.")
        else:
            try:
                audit = api_call("POST", f"/reviews/{rid}", headers,
                                 json={"decision": decision, "reason": reason.strip()})
                st.session_state.reviews[(owner, rid)] = audit
                st.success(f"Decision recorded: {audit.get('decision')}")
                st.json(audit)
            except BackendError as exc:
                st.error(str(exc))
    audit_items = [(rid, audit) for (review_owner, rid), audit in
                   st.session_state.reviews.items() if review_owner == owner]
    if audit_items:
        with st.expander("Decisions recorded in this browser"):
            st.json([{"request_id": rid, **audit} for rid, audit in audit_items])

with eval_tab:
    st.subheader("Golden dataset evaluation")
    st.caption("Reads existing report files from your project. It does not run an evaluation "
               "or invent metrics. Use the terminal commands to refresh reports.")
    reports = sorted((ROOT / "reports").glob("release_*.json"))
    if not reports:
        st.info("No report files found. Generate one from the project root:")
        st.code("python scripts/evaluate_release.py", language="bash")
    else:
        report_path = st.selectbox("Evaluation report", reports,
                                   format_func=lambda p: p.name)
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            workflow = report.get("workflow", {})
            tool_eval = report.get("tool_evaluation", {})
            retrieval = report.get("retrieval", {})
            st.caption(f"Report execution mode: {report.get('mode', 'Unknown')}")
            a, b, c, d = st.columns(4)
            a.metric("Workflow cases", f"{workflow.get('passed', '—')}/{workflow.get('total', '—')}")
            b.metric("Tool cases", f"{tool_eval.get('passed', '—')}/{tool_eval.get('total', '—')}")
            recall = retrieval.get("recall_at_k")
            mrr = retrieval.get("mrr")
            c.metric("Recall@5", f"{recall:.1%}" if isinstance(recall, (int, float)) else "—")
            d.metric("MRR", f"{mrr:.3f}" if isinstance(mrr, (int, float)) else "—")
            st.caption("Retrieval metrics describe candidate ranking, not guaranteed answer faithfulness.")
            if "unanswerable_empty_rate" in retrieval:
                st.write(f"Empty retrieval rate on unanswerable cases: {retrieval['unanswerable_empty_rate']:.1%}")
            if workflow.get("details"):
                st.subheader("Golden request outcomes")
                st.dataframe([{"case": case.get("id"), "passed": case.get("passed"),
                               "intent": case.get("actual_intent", "—"),
                               "workers": ", ".join(case.get("actual_workers", [])),
                               "latency_ms": case.get("latency_ms")}
                              for case in workflow["details"]],
                             hide_index=True, width="stretch")
            with st.expander("Complete evaluation report"):
                st.json(report, expanded=False)
            st.download_button("Download report", report_path.read_bytes(),
                               file_name=report_path.name, mime="application/json", key="eval-download")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            st.error("Report could not be read. Rerun the evaluation script.")
    st.subheader("Run tests from the project terminal")
    st.code("python -m pytest\npython scripts/evaluate_release.py\n"
            "python scripts/evaluate_release.py --mode gemini", language="bash")
