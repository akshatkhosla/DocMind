"""
Agent Loop — DocMind
====================
This is the heart of DocMind: an agentic loop that:

  1. Sends the user's message + conversation history to Claude
  2. If Claude wants to call a tool → execute it → send result back
  3. Repeat until Claude produces a final text response

AGENTIC LOOP DIAGRAM:

  User message
      │
      ▼
  ┌─────────────────────────────────────────┐
  │  Claude API  (with tools in context)    │
  └───────────────────┬─────────────────────┘
                      │
           ┌──────────┴──────────┐
           │                     │
      tool_use block         text block
           │                     │
           ▼                     ▼
     execute_tool()        Final answer ✓
           │
           ▼
     tool_result message
           │
           └──────► Claude API again …

WHY AN AGENTIC LOOP?
  Claude may need to call multiple tools in sequence.  E.g.:
    1. Call list_documents to see what's available
    2. Call search_documents with a focused query
    3. Call search_documents again with a follow-up query
    4. Synthesise a final answer
  The loop keeps running until Claude stops requesting tools.
"""

import logging
import json
import os
from typing import Generator
import google.generativeai as genai
from agent.tools import execute_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are DocMind, an expert document analyst.
You have tools to search the user's uploaded documents.
ALWAYS use your tools before answering. Never hallucinate facts.
When you want to call a tool, respond with ONLY this exact format:
TOOL_CALL: {"tool": "search_documents", "input": {"query": "..."}}
When you have enough information, respond normally with your final answer.
"""

MAX_ITERATIONS = 6

def run_agent(user_message: str, history: list, api_key: str) -> Generator:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY", ""))
    model = genai.GenerativeModel("gemini-2.5-flash")  # free tier model

    messages = ""
    for turn in history:
        role = "User" if turn["role"] == "user" else "Assistant"
        messages += f"{role}: {turn['content']}\n"
    messages += f"User: {user_message}\nAssistant:"

    full_prompt = SYSTEM_PROMPT + "\n\n" + messages

    for iteration in range(MAX_ITERATIONS):
        response = model.generate_content(full_prompt)
        text = response.text.strip()

        if "TOOL_CALL:" in text:
            try:
                json_str = text.split("TOOL_CALL:")[1].strip()
                call = json.loads(json_str)
                tool_name = call["tool"]
                tool_input = call["input"]

                yield f'<<EVENT>>{json.dumps({"type": "tool_call", "tool": tool_name, "input": tool_input})}\n'

                result = execute_tool(tool_name, tool_input)
                full_prompt += f"\n{text}\nTOOL_RESULT: {result}\nAssistant:"
            except Exception as e:
                logger.error("Tool parse error: %s", e)
                break
        else:
            yield from _stream_text(text)
            return

def _stream_text(text: str) -> Generator:
    words = text.split(" ")
    for i, word in enumerate(words):
        yield word + (" " if i < len(words) - 1 else "")

def serialize_history(history: list) -> list:
    return [
        {"role": t["role"], "content": t["content"]}
        for t in history
        if t.get("role") in ("user", "assistant") and isinstance(t.get("content"), str)
    ]