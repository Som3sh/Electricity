import os
import pickle
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

PDF_SOURCE_PATH = "Electricity_Act_2003.pdf"
VECTOR_STORE_PATH = "vector_store.pkl"

def create_knowledge_base():
    """
    Loads the Electricity Act 2003 PDF, splits it into manageable chunks,
    creates vector embeddings, and saves them to a local vector store.
    """
    if not os.path.exists(PDF_SOURCE_PATH):
        print(f"Error: The source file was not found at '{PDF_SOURCE_PATH}'")
        print("Please download the Electricity Act 2003, save it as 'Electricity_Act_2003.pdf', and place it in the same directory.")
        return

    print("Knowledge base not found. Starting creation process...")

    # 1. Load the document
    print("Step 1/4: Loading the Electricity Act 2003 PDF...")
    loader = PyPDFLoader(PDF_SOURCE_PATH)
    documents = loader.load()
    print(f"Successfully loaded {len(documents)} pages from the document.")

    # 2. Split the document into chunks
    print("Step 2/4: Splitting the document into smaller text chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_documents(documents)
    print(f"Document split into {len(chunks)} chunks.")

    # 3. Create embeddings
    # We are using a popular open-source model to create the embeddings.
    # The first time you run this, it will download the model (approx. 90MB).
    print("Step 3/4: Creating text embeddings with HuggingFace model...")
    # Using a SentenceTransformer model for high-quality embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Create a FAISS vector store and save it
    # FAISS is a library from Facebook AI for efficient similarity search.
    print("Step 4/4: Building and saving the FAISS vector store...")
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Save the vector store to a file using pickle
    with open(VECTOR_STORE_PATH, "wb") as f:
        pickle.dump(vector_store, f)

    print("\n----------------------------------------------------")
    print(f"Success! Knowledge base created and saved to '{VECTOR_STORE_PATH}'")
    print("----------------------------------------------------")


if __name__ == "__main__":
    # Check if the knowledge base (vector store) already exists
    if os.path.exists(VECTOR_STORE_PATH):
        print(f"Knowledge base '{VECTOR_STORE_PATH}' already exists. No action needed.")
        print("You can now proceed to the next step: building the query engine.")
    else:
        create_knowledge_base()

