import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_PATH = "chroma_db"
DOC_DIR = "docs"

def load_documents():
    docs = []
    # Checks for docs if they exist or not
    if not os.path.exists(DOC_DIR):
        raise FileNotFoundError(f"Directory '{DOC_DIR}' not found. Please create it and add PDFs.")
        
    for file in os.listdir(DOC_DIR):
        path = os.path.join(DOC_DIR, file)
        if file.endswith(".pdf"):
            print(f"Loading {file}...")
            docs.extend(PyPDFLoader(path).load())
        elif file.endswith(".txt"):
            print(f"Loading {file}...")
            docs.extend(TextLoader(path).load())
    return docs

def ingest():
    documents = load_documents()
    if not documents:
        raise SystemExit("No documents found in docs/. Add .pdf or .txt files first.")

    print(f"Loaded {len(documents)} pages. Splitting into chunks...")
    
    # Split text into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, 
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks. Generating embeddings (this may take a minute)...")
    
    # Load the free local embedding model
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # Create the vector database and save it to disk
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
    )
    print(f"Success! Database saved to '{CHROMA_PATH}/'.")

if __name__ == "__main__":
    ingest()