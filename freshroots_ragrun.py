import chromadb
from llama_index.core import PromptTemplate, Settings, StorageContext, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.query_engine import RetrieverQueryEngine
print("Successfully loaded the packages.")

# loaded llama3.2 model
llm = None
Settings.llm=Ollama(model="llama3.2", request_timeout=360.0)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
Settings.embed_model = embed_model

# initialize client
db = chromadb.PersistentClient(path="./chroma_db")

# create collection
chroma_collection = db.get_or_create_collection("freshroots")

# assign chroma as the vector_store to the context
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# create your index
index = VectorStoreIndex.from_vector_store(
    vector_store, storage_context=storage_context
)

# defining a new prompt template
custom_prompt = PromptTemplate(
    "You are a business person and sales representative. Based on the context below, answer the question.\n\nContext:\n{context_str}\n\nQuestion: {query_str}\n\nAnswer:"
)

query_engine = RetrieverQueryEngine.from_args(
    retriever=index.as_retriever(similarity_top_k=2),
    llm=Settings.llm,
    text_qa_template=custom_prompt
)


question1 = "What is FreshRoots?"
print(question1)
response1 = query_engine.query(question1)
print(response1)

question2 = "What are the pricing strategy of FreshRoots?"
print(question2)
response = query_engine.query(question2)
print(response)
