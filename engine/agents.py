from dotenv import load_dotenv
load_dotenv()

import json
from typing import List
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from .db import HybridVectorStore

llm = ChatOpenAI(model="gpt-4o", temperature=0)
search_tool = TavilySearchResults(k=3)
vdb = HybridVectorStore()

def researcher_node(state):
    query = state['query']

    # 1. Web Search
    web_results = search_tool.invoke(query)
    context_str = [r['content'] for r in web_results]

    # 2. Store in Qdrant
    vdb.upsert_docs(context_str)

    # 3. Generate initial report
    prompt = f"Write a professional research report on '{query}' using context: {context_str}"
    res = llm.invoke(prompt)

    return {
        "report": res.content,
        "context": context_str,
        "status": "Researcher finished gathering data.",
        "iterations": state.get("iterations", 0) + 1
    }

def critic_node(state):
    report = state['report']
    context = state['context']

    prompt = f"""
    Review the following report against the context.
    1. Identify hallucinations.
    2. Rate confidence 0.0 to 1.0.

    Context: {context}
    Report: {report}

    Return JSON only: {{"score": float, "critique": string}}
    """
    res = llm.invoke(prompt)
    try:
        content = res.content.replace("```json", "").replace("```", "")
        verification = json.loads(content)
    except:
        verification = {"score": 0.5, "critique": "Failed to parse critique."}

    return {
        "confidence_score": verification.get('score', 0),
        "critique": verification.get('critique', ""),
        "status": f"Critic assigned confidence: {verification.get('score')}"
    }