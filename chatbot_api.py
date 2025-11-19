from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import os, hashlib, re
from dotenv import load_dotenv
from typing_extensions import TypedDict
from typing import Annotated

PDF_PATH = "deep_learning_imp.pdf"
PINECONE_INDEX = "chatbot-index"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RAG_CHUNK_SIZE = 1000
RAG_CHUNK_OVERLAP = 200
MAX_RAG_DOCS = 5

load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")
pinecone_env = os.getenv("PINECONE_ENVIRONMENT")

def hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def is_similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    a_norm = re.sub(r"\s+", " ", a.strip().lower())
    b_norm = re.sub(r"\s+", " ", b.strip().lower())
    return a_norm in b_norm or b_norm in a_norm or a_norm == b_norm

def setup_rag_pipeline():
    print("Setting up RAG pipeline from PDF...")
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}.")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=RAG_CHUNK_SIZE, chunk_overlap=RAG_CHUNK_OVERLAP)
    splits = splitter.split_documents(docs)
    print(f" - Loaded {len(docs)} pages, split into {len(splits)} chunks.")

    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    pc = Pinecone(environment=pinecone_env)
    vectorstore = PineconeVectorStore.from_documents(
        documents=splits, embedding=embedding_model, index_name=PINECONE_INDEX
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": MAX_RAG_DOCS})
    print("RAG pipeline setup complete.")
    return retriever

retriever = setup_rag_pipeline()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
system_prompt = SystemMessage(content=(
    "You are a helpful AI assistant with memory of our conversation. "
    "Remember what we've discussed and refer to previous context when relevant. "
    "You have access to a PDF knowledge source about deep learning. "
    "Be conversational, remember user details, and provide helpful responses. "
    "If the user asks about their name or previous messages, refer to our conversation history."
))

_last_assistant_text = ""

def search_pdf_summary(query: str) -> str:
    global _last_assistant_text
    try:
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant information found in the PDF."
        seen = set()
        unique_chunks = []
        for d in docs[:MAX_RAG_DOCS]:
            content = getattr(d, "page_content", str(d))
            h = hash_text(content)
            if h not in seen:
                seen.add(h)
                unique_chunks.append(content)
        combined_text = "\n\n".join(unique_chunks)
        summary_prompt = f"Summarize the following text in 3–5 sentences, clearly and concisely:\n\n{combined_text}"
        summary = llm.invoke([system_prompt, HumanMessage(content=summary_prompt)])
        result = summary.content if hasattr(summary, "content") else str(summary)
        if is_similar(result, _last_assistant_text):
            result += "\n(Additional info can be provided if needed.)"
        _last_assistant_text = result
        return result
    except Exception as e:
        return f"Error retrieving PDF: {e}"

def calculate(expression: str) -> str:
    try:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", expression)
        if len(numbers) < 2:
            return "Provide two numbers for calculation."
        num1 = float(numbers[0]) if "." in numbers[0] else int(numbers[0])
        num2 = float(numbers[1]) if "." in numbers[1] else int(numbers[1])
        if any(op in expression for op in ["+", "add", "plus"]):
            return f"{num1} + {num2} = {num1 + num2}"
        if any(op in expression for op in ["-", "subtract", "minus"]):
            return f"{num1} - {num2} = {num1 - num2}"
        if any(op in expression for op in ["*", "x", "multiply", "times"]):
            return f"{num1} × {num2} = {num1 * num2}"
        if any(op in expression for op in ["/", "divide"]):
            if num2 == 0:
                return "Cannot divide by zero."
            return f"{num1} ÷ {num2} = {num1 / num2}"
        return "Supported operations: add (+), subtract (-), multiply (*), divide (/)"
    except Exception as e:
        return f"Error: {e}"

class State(TypedDict):
    messages: Annotated[list, add_messages]

def agent_node(state: State):
    global _last_assistant_text
    messages = state["messages"]
    if not messages:
        return {"messages": [AIMessage(content="Send a question, please.")]}

    # Get current user message
    user_msg = messages[-1].content
    user_lower = user_msg.lower()
    
    # Build conversation context from all messages
    conversation_context = ""
    if len(messages) > 1:
        conversation_context = "\n".join([
            f"User: {msg.content}" if isinstance(msg, HumanMessage) else f"Assistant: {msg.content}"
            for msg in messages[:-1]  # All except current message
        ])

    pdf_keywords = ["pdf", "document", "deep learning", "machine learning", "neural", "chapter", "section"]
    calc_keywords = ["calculate", "add", "subtract", "multiply", "divide", "+", "-", "*", "/"]

    if any(k in user_lower for k in pdf_keywords):
        result = search_pdf_summary(user_msg)
    elif any(k in user_lower for k in calc_keywords):
        result = calculate(user_msg)
    else:
        # Include conversation history in the prompt
        if conversation_context:
            enhanced_prompt = f"Previous conversation:\n{conversation_context}\n\nCurrent question: {user_msg}"
        else:
            enhanced_prompt = user_msg
            
        prompt = [system_prompt, HumanMessage(content=enhanced_prompt)]
        response = llm.invoke(prompt)
        result = response.content if hasattr(response, "content") else str(response)

    if is_similar(result, _last_assistant_text):
        result += "\n(Let me know if you need more details!)"
    _last_assistant_text = result
    return {"messages": [AIMessage(content=result)]}

graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)
graph_builder.set_entry_point("agent")
graph_builder.add_edge("agent", END)
memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)

# FastAPI App with CORS
app = FastAPI(title="RAG Chatbot API")

# Add CORS middleware - YE IMPORTANT HAI!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Browser ke liye
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

# Global conversation storage
conversation_memory = []

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    global conversation_memory
    user_message = req.message
    print(f"Received message: {user_message}")
    
    try:
        # Add user message to memory
        conversation_memory.append({"role": "user", "content": user_message})
        
        # Keep only last 10 messages to avoid token limit
        if len(conversation_memory) > 10:
            conversation_memory = conversation_memory[-10:]
        
        # Create messages for LangGraph including conversation history
        all_messages = [HumanMessage(content=msg["content"]) if msg["role"] == "user" 
                       else AIMessage(content=msg["content"]) for msg in conversation_memory]
        
        result = graph.invoke(
            {"messages": all_messages},
            config={"configurable": {"thread_id": "persistent-chat-session"}}
        )
        
        response_text = result["messages"][-1].content
        print(f"Sending response: {response_text}")
        
        # Add AI response to memory
        conversation_memory.append({"role": "assistant", "content": response_text})
        
        return {
            "reply": response_text,
            "response": response_text,
            "status": "success"
        }
    except Exception as e:
        print(f"Error: {e}")
        return {
            "error": str(e),
            "reply": f"Error: {str(e)}",
            "response": f"Error: {str(e)}",
            "status": "error"
        }

@app.get("/")
async def root():
    return {"message": "RAG Chatbot API is running. Use POST /chat"}

# Test endpoint - Browser me directly test kar sakte ho
@app.get("/test")
async def test():
    return {"message": "API is working!", "status": "OK"}

# Clear conversation memory
@app.post("/clear")
async def clear_conversation():
    global conversation_memory
    conversation_memory = []
    return {"message": "Conversation memory cleared", "status": "success"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)