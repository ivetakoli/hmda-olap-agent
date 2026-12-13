"""A thin Streamlit page: it calls the API and shows what came back. No logic lives here."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://api:18000")
TOKEN = os.environ.get("API_AUTH_TOKEN")

st.set_page_config(page_title="HMDA OLAP Agent")
st.title("HMDA OLAP Agent")
st.caption("Answers questions over public HMDA mortgage data with read-only SQL.")

question = st.text_input("Question", max_chars=1000, placeholder="What was the denial rate by year?")
if question:
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    try:
        response = httpx.post(f"{API_URL}/ask", json={"question": question}, headers=headers, timeout=90)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        st.error(f"The API did not answer: {type(exc).__name__}")
        st.stop()
    body = response.json()

    # st.text renders plain text only. Model output and data values are never treated as
    # Markdown or HTML, so a poisoned value cannot inject links, images or script.
    st.text(body["answer"])
    for assumption in body["assumptions"]:
        st.text(f"Assumption: {assumption}")
    if body["rows"]:
        st.dataframe([dict(zip(body["columns"], row, strict=True)) for row in body["rows"]])
    if body["sql"]:
        st.code(body["sql"], language="sql")
    for label, entries in (("Definitions", body["definitions"]), ("Caveats", body["caveats"])):
        if entries:
            st.subheader(label)
            for entry in entries:
                st.text(f"- {entry}")
    st.caption(
        f"Status {body['status']} · dataset {body['dataset_version']} · "
        f"contract {body['contract_version']} · trace {body['trace_id']}"
    )
