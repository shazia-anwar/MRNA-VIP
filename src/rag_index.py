import time

from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

BASE_DIR = Path(__file__).resolve().parents[1]

GUIDELINES_PATH = BASE_DIR / "data" / "mrna_safety_guidelines.txt"
CHROMA_DIR = BASE_DIR / "outputs" / "chroma_store"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

COLLECTION_NAME = "mrna_safety_guidelines"

def load_guidelines():
    """Load the mRNA safety guidelines document."""
    
    if not GUIDELINES_PATH.exists():
        raise FileNotFoundError(
            f"Guidelines file not found: {GUIDELINES_PATH}"
        )
    
    loader = TextLoader(
        str(GUIDELINES_PATH),
        encoding="utf-8"
    )
    
    documents = loader.load()
    
    print("Guidelines loaded successfully.")
    print("Number of documents:", len(documents))
    
    return documents


def split_guidelines(documents):
    """Split guidelines into smaller text chunks."""
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "]
    )
    
    chunks = splitter.split_documents(documents)
    
    print("Total text chunks:", len(chunks))
    
    return chunks

def create_vector_store(chunks):
    """Generate embeddings and store chunks in Chroma."""
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR)
    )
    
    print("Chroma vector database created successfully.")
    print("Database location:", CHROMA_DIR)
    
    return vector_store

def load_vector_store():
    """Load the existing Chroma vector database."""
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )
    
    return vector_store

def query_guidelines(question, vector_store=None, top_k=3):
    """Retrieve relevant guideline chunks and measure latency."""
    
    if vector_store is None:
        vector_store = load_vector_store()
    
    start_time = time.perf_counter()
    
    results = vector_store.similarity_search(
        question,
        k=top_k
    )
    
    latency = time.perf_counter() - start_time
    
    return results, latency


if __name__ == "__main__":
    
    documents = load_guidelines()
    chunks = split_guidelines(documents)
    
    vector_store = create_vector_store(chunks)
    
    questions = [
        "What are the common safety considerations for mRNA vaccines?",
        "What factors should be considered when evaluating patient reactions?",
        "What are the recommended vaccine storage conditions?",
        "What information is important for vaccine dosage assessment?",
        "What precautions should be considered for patients with prior reactions?"
    ]
    
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    log_path = REPORT_DIR / "rag_retrieval_log.txt"
    
    with open(log_path, "w", encoding="utf-8") as log_file:
    
        for index, question in enumerate(questions, start=1):
            
            results, latency = query_guidelines(
                question,
                vector_store=vector_store,
                top_k=3
            )
            
            print(f"\nQuestion {index}: {question}")
            print(f"Retrieval latency: {latency:.4f} seconds")
            
            log_file.write(f"Question {index}: {question}\n")
            log_file.write(
                f"Retrieval latency: {latency:.4f} seconds\n"
            )
            
            for result_number, document in enumerate(results, start=1):
                
                content = document.page_content
                
                print(f"\nRetrieved chunk {result_number}:")
                print(content[:500])
                
                log_file.write(
                    f"\nRetrieved chunk {result_number}:\n"
                )
                log_file.write(content + "\n")
                
            log_file.write("\n" + "=" * 60 + "\n\n")
    
    print("\nRAG retrieval testing completed.")
    print("Retrieval log saved at:", log_path)
