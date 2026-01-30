import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# find the paths
data_path = "data/knowledge"
db_path = "data/vector_db"

def build_vector_db():
    print("Loading knowledge base")

    # load whatever knowledge files we have
    documents = []
    for filename in os.listdir(data_path):
        file_path = os.path.join(data_path, filename)
        loader = TextLoader(file_path)
        documents.extend(loader.load())
        print(f"Found {filename}")

    if not documents:
        return
    
    # split the text into chunks
    text_splitter = CharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # embed them and save them
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)

    db.save_local(db_path)

if __name__ == "__main__":
    build_vector_db()