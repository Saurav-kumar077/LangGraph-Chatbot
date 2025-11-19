
from typing import Annotated
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import re
import hashlib
from pydantic import BaseModel

PDF_PATH = "deep_learning_imp.pdf"
PINECONE_INDEX = "chatbot-index"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RAG_CHUNK_SIZE = 1000
RAG_CHUNK_OVERLAP = 200
MAX_RAG_DOCS = 5


load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_env = os.getenv("PINECONE_ENVIRONMENT")

def hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def is_similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    a_norm = re.sub(r"\s+", " ", a.strip().lower())
    b_norm = re.sub(r"\s+", " ", b.strip().lower())
    return a_norm in b_norm or b_norm in a_norm or a_norm == b_norm

#RAG PIPELINE

def setup_rag_pipeline():
    print("Setting up RAG pipeline ...")
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}.")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    if not docs:
        raise RuntimeError("PDF is empty or could not be loaded.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=RAG_CHUNK_SIZE, chunk_overlap=RAG_CHUNK_OVERLAP)
    splits = splitter.split_documents(docs)
    print(f" - Loaded {len(docs)} pages, split into {len(splits)} chunks.")

    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    pc = Pinecone(api_key=pinecone_api_key, environment=pinecone_env) if pinecone_api_key else Pinecone()
    vectorstore = PineconeVectorStore.from_documents(documents=splits, embedding=embedding_model, index_name=PINECONE_INDEX)
    retriever = vectorstore.as_retriever(search_kwargs={"k": MAX_RAG_DOCS})
    print("RAG pipeline setup complete.")
    return retriever

retriever = setup_rag_pipeline()

#pdf search+context summary
def search_pdf_summary(query: str) -> str:
    if not retriever:
        return "RAG not available."
    try:
        
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant information found in the PDF."
        # remove duplicate chunks
        seen = set()
        unique_chunks = []
        for d in docs[:MAX_RAG_DOCS]:
            content = getattr(d, "page_content", str(d))
            h = hash_text(content)
            if h not in seen:
                seen.add(h)
                unique_chunks.append(content)
        combined_text = "\n\n".join(unique_chunks)
        # Summarize using LLM
        summary_prompt = f"Summarize the following text in 3–5 sentences, clearly and concisely:\n\n{combined_text}"
        summary = llm.invoke([SystemMessage(content=summary_prompt)])
        if hasattr(summary, "content"):
            return summary.content
        return str(summary)
    except Exception as e:
        return f"Error retrieving PDF: {e}"
#calculator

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

#LLM and State
class State(TypedDict):
    messages: Annotated[list, add_messages]

system_prompt = SystemMessage(content=(
    "You are a concise, helpful AI assistant. "
    "You have access to a PDF knowledge source. "
    "Summarize information clearly, avoid repeating content, and be brief."
))

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

_last_assistant_text = ""

def agent_node(state: State):
    global _last_assistant_text
    messages = state["messages"]
    if not messages:
        return {"messages": [AIMessage(content="Send a question, please.")]}
    user_msg = messages[-1].content
    user_lower = user_msg.lower()

    pdf_keywords = ["pdf", "document", "deep learning", "machine learning", "neural", "chapter", "section"]
    calc_keywords = ["calculate", "add", "subtract", "multiply", "divide", "+", "-", "*", "/"]

    if any(k in user_lower for k in pdf_keywords):
        result = search_pdf_summary(user_msg)
    elif any(k in user_lower for k in calc_keywords):
        result = calculate(user_msg)
    else:
        # Default: LLM
        prompt = [system_prompt, HumanMessage(content=user_msg)]
        response = llm.invoke(prompt)
        result = response.content if hasattr(response, "content") else str(response)

    # Deduplicate
    if is_similar(result, _last_assistant_text):
        result += "\n(Additional info can be provided if needed.)"
    _last_assistant_text = result
    return {"messages": [AIMessage(content=result)]}
# Graph

graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)
graph_builder.set_entry_point("agent")
graph_builder.add_edge("agent", END)
memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)


def main():
    print("\n🤖 RAG Chatbot with summary ready!")
    print(" • Ask PDF questions (e.g., include 'pdf', 'deep learning')")
    print(" • Do calculations (e.g., 'calculate 15 + 25')")
    print(" • Type 'exit' to quit\n")

    config = {"configurable": {"thread_id": "chat-session-1"}}
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break
        if not user_input: continue
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break
        try:
            result = graph.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
            if result and "messages" in result and result["messages"]:
                print("AI:", result["messages"][-1].content, "\n")
            else:
                print("AI: Could not process request.\n")
        except Exception as e:
            print(f"❌ Error: {e}\n")

if __name__ == "__main__":
    main()
