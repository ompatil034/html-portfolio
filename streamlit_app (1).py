"""KnowledgeHub's role-specific UI. All permissions and persistence live in FastAPI."""
import os
import json
import httpx
import pandas as pd
import streamlit as st

BASE=os.environ.get("KNOWLEDGEHUB_API_URL","http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="KnowledgeHub | Insurance Operations",page_icon="🛡️",layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {font-family:system-ui,sans-serif}
[data-testid="stSidebar"] {border-right:1px solid rgba(128,128,128,.18)}
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:12px}
</style>
""",unsafe_allow_html=True)

def clear_identity():
    for key in list(st.session_state):
        del st.session_state[key]

def api(method,path,**kwargs):
    headers={"Authorization":"Bearer "+st.session_state.token} if st.session_state.get("token") else {}
    try:
        response=httpx.request(method,BASE+path,headers=headers,timeout=240,trust_env=False,**kwargs)
        if response.status_code==401 and st.session_state.get("token"):
            clear_identity();st.rerun()
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:message=exc.response.json().get("detail","Request failed")
        except Exception:message="Request failed"
        st.error(str(message))
    except httpx.RequestError:
        st.error("Cannot connect to the backend. Start it in Terminal 1 and try again.")
    return None

def sign_in():
    st.title("KnowledgeHub")
    st.subheader("Insurance operations")
    st.caption("Sign in with your assigned account to access the claim workspace.")
    left,right=st.columns([1,1])
    with left:
        with st.form("sign_in"):
            username=st.text_input("Username")
            password=st.text_input("Password",type="password")
            submitted=st.form_submit_button("Sign in",type="primary",use_container_width=True)
        if submitted:
            if not username or not password:
                st.warning("Enter your username and password.")
            else:
                result=api("POST","/auth/login",json={"username":username.strip(),"password":password})
                if result:
                    st.session_state.token=result["access_token"]
                    st.rerun()
    with right:
        st.info("Claims officers investigate claims and request reviews. Claims reviewers make and record decisions. Your account determines your access.")

def details(result,review=None):
    if not result:return
    cols=st.columns(3)
    cols[0].metric("Specialists",len(result.get("findings",[])))
    cols[1].metric("Tool events",sum("tool" in t for t in result.get("trace",[])))
    cols[2].metric("Citations",len(result.get("citations",[])))
    if review:
        st.success(f"Review recorded: {review['decision'].title()} — {review.get('reviewer','legacy reviewer')}")
        st.caption(review.get("status_note",""))
        st.write("Reason:",review.get("reason",""))
    elif result.get("human_review_required"):
        st.warning("Awaiting a separate reviewer. No claim status was changed automatically.")
    st.caption(f"Intent: {result.get('intent','—')} · Claim: {result.get('claim_id') or '—'} · Earlier turns: {result.get('history_turns',0)}")
    sources,specialists,execution,callbacks,checkpoint=st.tabs(["Sources","Specialists","Execution","Callbacks","Checkpoint"])
    with sources:
        if not result.get("citations"):st.caption("No source citations for this turn.")
        for i,c in enumerate(result.get("citations",[]),1):
            with st.expander(f"{i}. {c.get('document_id')} · page {c.get('page')}"):
                st.caption(c.get("source",""))
                st.write(c.get("text",""))
    with specialists:
        for f in result.get("findings",[]):
            with st.expander(f"{f['worker'].title()} agent"):
                st.write(f["summary"]);st.json(f.get("data",{}))
        if not result.get("findings"):st.caption("No insurance specialist needed.")
    with execution:st.json(result.get("trace",[]))
    with callbacks:
        rows=result.get("callbacks",[])
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        else:st.caption("No callback records.")
    with checkpoint:
        st.write("Request ID")
        st.code(result.get("request_id","—"))
        st.write("Persistent graph thread")
        st.code(result.get("checkpoint_thread","—"))
        st.caption("A reviewer resumes the saved checkpoint using the review queue.")
    # Download belongs to the account authorised to view this record.
    st.download_button("Download trace",json.dumps({"result":result,"review":review},indent=2),
                      file_name=f"trace-{result.get('request_id','run')}.json",mime="application/json",
                      key=f"download_{result.get('request_id','run')}_{st.session_state.get('page','')}")

def readable(value):
    return str(value).replace("_"," ").title()

PROMPTS={
    "Choose a demonstration…":"",
    "Multi-agent assessment":"Assess claim CLM-1004",
    "Policy retrieval":"What does POL-002 say about own vehicle damage?",
    "Claim lookup":"Look up claim CLM-1004",
    "Repair estimate":"Calculate repair estimate for CLM-1004",
    "Evidence check":"What evidence is missing for CLM-1003?",
    "Research":"Compare POL-001 and POL-002",
    "Unknown claim":"Look up claim CLM-9999",
}

def chat_sidebar():
    chats=api("GET","/chats")
    if chats is None:return None
    rows=chats["chats"]
    def start_chat():
        created=api("POST","/chats")
        if created:
            st.session_state.active_chat=created["session_id"]
            st.session_state.page="Assistant"
    st.sidebar.button("＋ New conversation",use_container_width=True,on_click=start_chat)
    if not rows:
        created=api("POST","/chats")
        if created:
            st.session_state.active_chat=created["session_id"];st.rerun()
        return None
    ids=[r["session_id"] for r in rows];titles={r["session_id"]:r["title"] for r in rows}
    if st.session_state.get("active_chat") not in ids:
        st.session_state.active_chat=ids[0]
    st.sidebar.markdown("#### Conversations")
    # Buttons avoid stale widget selection when a new chat is created.
    def select_chat(sid):
        st.session_state.active_chat=sid
        st.session_state.page="Assistant"
    for sid in ids:
        st.sidebar.button(titles[sid],key=f"chat_{sid}",use_container_width=True,
                          type="primary" if sid==st.session_state.active_chat else "secondary",
                          on_click=select_chat,args=(sid,))
    return st.session_state.active_chat

def submit(question,sid):
    with st.status("Processing with Gemini…",expanded=True) as status:
        # Stream real graph node updates, then reload the persisted session.
        try:
            with httpx.stream("POST",BASE+"/stream",headers={"Authorization":"Bearer "+st.session_state.token},
                              json={"question":question,"session_id":sid},timeout=240,trust_env=False) as response:
                if response.status_code==401:
                    clear_identity();st.rerun()
                response.raise_for_status()
                final=False
                for line in response.iter_lines():
                    if not line.startswith("data: "):continue
                    event=json.loads(line[6:])
                    if event["event"]=="progress":st.write(event["node"].replace("_"," ").title())
                    elif event["event"] in {"complete","awaiting_review"}:final=True
                    elif event["event"]=="error":st.error(event["message"])
                status.update(label="Saved to conversation" if final else "Request failed",state="complete" if final else "error")
                return final
        except (httpx.HTTPError,ValueError):
            status.update(label="Request failed. Check backend logs or retry.",state="error")
            return False

def assistant(sid):
    st.title("Insurance assistant")
    st.caption("Ask about policies, claims and repair estimates, or continue a conversation.")
    history=api("GET",f"/chats/{sid}")
    if history is None:return
    turns=history["turns"]
    prompt=st.selectbox("Demonstration prompts",list(PROMPTS))
    if PROMPTS[prompt] and st.button("Run demonstration"):
        if submit(PROMPTS[prompt],sid):st.rerun()
    if not turns:st.info("Start with a question, or choose a demonstration prompt.")
    for turn in turns:
        with st.chat_message("user"):st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if turn.get("result"):
                with st.expander("Sources and execution details"):
                    details(turn["result"],turn.get("review"))
    if question:=st.chat_input("Ask KnowledgeHub…",max_chars=2000):
        with st.chat_message("user"):st.write(question)
        if submit(question,sid):st.rerun()

@st.fragment(run_every="10s")
def claims(sid):
    st.title("Existing claims")
    st.caption("The register automatically refreshes every 10 seconds. You can also refresh it manually.")
    st.button("Refresh register")
    data=api("GET","/claims")
    if not data:return
    rows=data["claims"];df=pd.DataFrame(rows)
    if df.empty:st.info("No claims available.");return
    a,b,c=st.columns(3)
    with a:statuses=st.multiselect("Status",sorted(df.claim_status.unique()),format_func=readable)
    with b:damage=st.multiselect("Damage",sorted(df.damage_type.unique()),format_func=readable)
    with c:severity=st.multiselect("Severity",sorted(df.severity.unique()),format_func=readable)
    a,b=st.columns(2)
    with a:team=st.multiselect("Assigned team",sorted(df.assigned_team.unique()),format_func=readable)
    with b:search=st.text_input("Search claim or policy number").strip().lower()
    filtered=df.copy()
    for column,selected in [("claim_status",statuses),("damage_type",damage),("severity",severity),("assigned_team",team)]:
        if selected:filtered=filtered[filtered[column].isin(selected)]
    if search:
        filtered=filtered[filtered.claim_id.str.lower().str.contains(search,regex=False)|filtered.policy_number.str.lower().str.contains(search,regex=False)]
    st.caption(f"Showing {len(filtered)} of {len(df)} claims")
    cols={"claim_id":"Claim ID","claim_status":"Status","policy_number":"Policy number","incident_date":"Incident date",
          "vehicle_type":"Vehicle","damage_type":"Damage","severity":"Severity","estimated_damage_amount":"Reported estimate (INR)",
          "assigned_team":"Assigned team","status_updated_at":"Last status update (UTC)"}
    view=filtered[list(cols)].copy()
    for col in ["claim_status","vehicle_type","damage_type","severity","assigned_team"]:view[col]=view[col].map(readable)
    st.dataframe(view.rename(columns=cols),hide_index=True,use_container_width=True)
    eligible=sorted(df.loc[df.claim_status=="under_review","claim_id"].tolist())
    st.subheader("Request a review")
    if eligible and sid:
        cid=st.selectbox("Under-review claim",eligible)
        if st.button("Assess and send to reviewer",type="primary"):
            if submit(f"Assess claim {cid}",sid):
                st.success("Assessment saved. Check My review requests for the result.")
    else:st.caption("No eligible under-review claims, or no active conversation.")

def review_list(is_reviewer=False):
    st.title("Reviewer workspace" if is_reviewer else "My review requests")
    if is_reviewer:st.caption("Review assessments submitted by claims officers. Only reviewers can record decisions.")
    st.button("Refresh requests")
    data=api("GET","/reviews")
    if data is None:return
    rows=data["reviews"]
    pending=[x for x in rows if not x["review"]];done=[x for x in rows if x["review"]]
    a,b=st.columns(2);a.metric("Awaiting review",len(pending));b.metric("Reviewed",len(done))
    tabs=st.tabs(["Pending requests","Review history"])
    for index,(tab,records) in enumerate(zip(tabs,[pending,done])):
        with tab:
            search=st.text_input("Filter by claim ID or officer",key=f"filter_{index}").strip().lower()
            if search:records=[x for x in records if search in f"{x['claim_id']} {x['officer']}".lower()]
            if not records:st.info("No matching requests.")
            for row in records:
                rid=row["request_id"];result=row["result"];audit=row["review"]
                title=f"{row['claim_id'] or 'General request'} · {row['officer']} · {audit['decision'].title() if audit else 'Pending'}"
                with st.expander(title):
                    st.write("Officer request:",row["question"])
                    st.write(result["answer"])
                    details(result,audit)
                    if is_reviewer and not audit:
                        with st.form(f"review_{rid}"):
                            eligible=(result.get("intent")=="assessment" and any(f.get("worker")=="case" and f.get("data",{}).get("claim_id")==row["claim_id"] and f.get("data",{}).get("claim_status")=="under_review" for f in result.get("findings",[])))
                            action=st.radio("Decision",["approve","reject","amend"] if eligible else ["amend"],horizontal=True,format_func=readable)
                            reason=st.text_area("Reason for decision",max_chars=500)
                            confirmed=st.checkbox("I have reviewed the assessment and source evidence.")
                            submitted=st.form_submit_button("Record decision",type="primary")
                        if submitted:
                            if not confirmed or len(reason.strip())<3:st.warning("Confirm the review and enter a reason.")
                            else:
                                result=api("POST",f"/reviews/{rid}",json={"decision":action,"reason":reason.strip()})
                                if result:
                                    st.session_state.notice=result.get("status_note","Decision recorded.")
                                    st.rerun()

def main():
    if not st.session_state.get("token"):sign_in();return
    user=api("GET","/auth/me")
    if not user:return
    st.sidebar.title("KnowledgeHub")
    st.sidebar.caption(f"Signed in: {user['username']} · {readable(user['role'])}")
    if st.sidebar.button("Sign out"):
        api("POST","/auth/logout");clear_identity();st.rerun()
    if st.session_state.get("notice"):st.success(st.session_state.pop("notice"))
    if user["role"]=="claims_officer":
        page=st.sidebar.radio("Workspace",["Assistant","Existing claims","My review requests"],key="page")
        sid=chat_sidebar()
        with st.sidebar.expander("Response preference"):
            preference=st.radio("Style",["detailed","brief"],horizontal=True)
            if st.button("Save preference"):api("PUT",f"/preference/{preference}");st.success("Saved")
            if st.button("Forget preference"):api("DELETE","/preference");st.success("Reset")
        if page=="Assistant" and sid:assistant(sid)
        elif page=="Existing claims":claims(sid)
        elif page=="My review requests":review_list()
    else:
        st.session_state["page"]="Reviewer workspace"
        review_list(is_reviewer=True)

if __name__=="__main__":
    main()
