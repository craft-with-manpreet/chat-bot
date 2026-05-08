import os
import json
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from groq import Groq
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Chatbot Backend with Web Search")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize clients globally to avoid instantiating them per-request
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

# Compile Regex globally for performance
LLAMA_TOOL_FALLBACK_REGEX = re.compile(r'<function=perform_web_search\s*(\{.*?\})\s*</function>')

class ChatMessage(BaseModel):
    role: str
    content: str
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

class ChatRequest(BaseModel):
    messages: List[ChatMessage]

def perform_web_search(query: str) -> str:
    """Searches the web using Tavily and returns a compiled string of results."""
    try:
        response = tavily_client.search(query=query, search_depth="basic", max_results=3)
        results = response.get("results")
        
        if not results:
            return "No results found for the query."
            
        return "\n\n".join(
            f"Title: {r.get('title')}\nSnippet: {r.get('content')}\nURL: {r.get('url')}" 
            for r in results
        )
    except Exception as e:
        return f"Error performing web search: {str(e)}. (Note: check your TAVILY_API_KEY)"

tools = [
    {
        "type": "function",
        "function": {
            "name": "perform_web_search",
            "description": "Searches the web for real-time information to answer the user's query. Use this only when you need up-to-date or specific factual information you don't know.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

SYSTEM_PROMPT = {
    "role": "system", 
    "content": "You are a helpful and concise AI assistant. You have access to a web search tool. Use it if you need real-time information. When you use the web search, summarize the results for the user and cite the source if possible. CRITICAL: When you need to call a tool, you must respond ONLY with a valid JSON object representing the tool call. However, when you are answering the user directly (like after receiving tool results), respond normally in conversational plain text."
}

@app.post("/api/chat")
async def chat_completion_endpoint(request: ChatRequest):
    try:
        # Convert Pydantic models back to dicts cleanly
        messages = [msg.model_dump(exclude_none=True) for msg in request.messages]
        
        if not any(msg["role"] == "system" for msg in messages):
            messages.insert(0, SYSTEM_PROMPT)

        chat_completion = client.chat.completions.create(
            messages=messages, 
            model="llama-3.3-70b-versatile", 
            temperature=0, 
            tools=tools,
            tool_choice="auto"
        )
        
        response_message = chat_completion.choices[0].message
        tool_calls = getattr(response_message, 'tool_calls', None)

        # Fallback: if Groq model output JSON directly instead of using tool_calls API
        if not tool_calls and response_message.content:
            try:
                parsed_content = json.loads(response_message.content)
                if isinstance(parsed_content, dict) and parsed_content.get("name") == "perform_web_search":
                    query = parsed_content.get("parameters", {}).get("query", "")
                    search_results = perform_web_search(query)
                    
                    messages.extend([
                        {"role": "assistant", "content": f"I will search the web for: {query}"},
                        {"role": "user", "content": f"Search Results: {search_results}"}
                    ])
                    
                    second_response = client.chat.completions.create(
                        messages=messages,
                        model="llama-3.3-70b-versatile",
                        temperature=0.5
                    )
                    return {"response": second_response.choices[0].message.content}
            except json.JSONDecodeError:
                pass

        # If Groq decides to call a tool normally
        if tool_calls:
            messages.append({
                "role": response_message.role,
                "content": response_message.content or "",
                "tool_calls": [
                    {
                        "id": t.id,
                        "type": t.type,
                        "function": {
                            "name": t.function.name,
                            "arguments": t.function.arguments
                        }
                    } for t in tool_calls
                ]
            })
            
            for tool_call in tool_calls:
                if tool_call.function.name == "perform_web_search":
                    function_args = json.loads(tool_call.function.arguments)
                    query = function_args.get("query")
                    
                    messages.append({
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": "perform_web_search",
                        "content": perform_web_search(query),
                    })

            second_response = client.chat.completions.create(
                messages=messages,
                model="llama-3.3-70b-versatile",
                temperature=0.5
            )
            return {"response": second_response.choices[0].message.content}
            
        return {"response": response_message.content}
        
    except Exception as e:
        error_str = str(e)
        if "tool_use_failed" in error_str:
            match = LLAMA_TOOL_FALLBACK_REGEX.search(error_str)
            if match:
                try:
                    json_str = match.group(1).replace("'", '"')
                    query = json.loads(json_str).get("query", "")
                    
                    messages.extend([
                        {"role": "assistant", "content": f"I will search the web for: {query}"},
                        {"role": "user", "content": f"Search Results: {perform_web_search(query)}"}
                    ])
                    
                    second_response = client.chat.completions.create(
                        messages=messages,
                        model="llama-3.3-70b-versatile",
                        temperature=0.5
                    )
                    return {"response": second_response.choices[0].message.content}
                except Exception as inner_e:
                    print(f"Inner error parsing fallback: {inner_e}")
                    
        print(f"Error in /api/chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
