# AI Chatbot Backend

This is the backend service for the AI Chatbot with real-time web search capabilities. It is built using FastAPI and integrates with Groq (LLaMA 3) for natural language processing and Tavily for web search capabilities via function calling.

## Features

- **FastAPI Framework**: High-performance, easy-to-use web framework for building APIs.
- **Groq Integration**: Utilizes the `llama-3.3-70b-versatile` model for fast and accurate responses.
- **Tavily Web Search**: Performs real-time web searches to answer queries requiring up-to-date information.
- **Function Calling**: The LLM autonomously decides when to trigger a web search based on the user's prompt.
- **CORS Enabled**: Configured to accept requests from the frontend application.

## Prerequisites

- Python 3.8+
- [Groq API Key](https://console.groq.com/keys)
- [Tavily API Key](https://tavily.com/)

## Installation

1. Clone the repository and navigate to the root directory.
2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```
3. Install the dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

Set your API keys as environment variables. `main.py` will read these to authenticate the services:

```bash
export GROQ_API_KEY="your-groq-api-key"
export TAVILY_API_KEY="your-tavily-api-key"
```

## Running the Server

Start the FastAPI backend using `uvicorn`:

```bash
python main.py
```

Or directly via uvicorn:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`. You can test the endpoints using the interactive API documentation at `http://localhost:8000/docs`.

## API Endpoints

- `POST /api/chat`: Accepts a list of messages and returns the AI's response, performing web searches if necessary.

## Demo
https://chat-bot-ui-master.vercel.app/
