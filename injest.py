# ingest_txt.py
import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.config import Property, DataType, Configure
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from weaviate.auth import AuthApiKey

# === CONFIG - change paths if needed ===
WEAVIATE_API_KEY_PATH = r"D:\desktop\guard_rail_1.txt"
WEAVIATE_URL = "https://dvh5jydtw2dlwgediih6q.c0.asia-southeast1.gcp.weaviate.cloud"
TEXT_FILE = r"D:\desktop\Day_28_Evaluation_Automation_(CI\CD for RAG)\Generative AI_doc.txt"  # your text file
OPENAI_KEY_PATH = r"D:\desktop\Key_GEN_AI.txt"
# load key
with open(WEAVIATE_API_KEY_PATH, "r") as f:
    WEAVIATE_API_KEY = f.read().strip()

with open(OPENAI_KEY_PATH, "r", encoding="utf-8") as f:
    OPENAI_API_KEY = f.read().strip()

# Set OpenAI key for text2vec-openai (if your class uses it)
os.environ["OPENAI_APIKEY"] = OPENAI_API_KEY

headers = {
    "X-OpenAI-Api-Key": OPENAI_API_KEY,
}

# Connect to Weaviate (v4 style)
auth = AuthApiKey(api_key=WEAVIATE_API_KEY)
client = weaviate.connect_to_weaviate_cloud(
    cluster_url=WEAVIATE_URL,
    auth_credentials=auth,
    headers=headers
)


print("✅ Connected to Weaviate:", client.is_ready())

# ensure collection exists with fields 'title' and 'content'
if not client.collections.exists("Document"):
    client.collections.create(
        name="Document",
        properties=[
            Property(name="title", data_type=DataType.TEXT),
            Property(name="content", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.text2vec_openai(model="text-embedding-3-small")
    )
    print("✅ Collection 'Document' created")
else:
    print("ℹ️ Collection 'Document' already exists.")

# read and split
with open(TEXT_FILE, "r", encoding="utf-8") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_text(text)
print(f"🔹 Prepared {len(chunks)} chunks to ingest.")

# ingest
with client.batch.dynamic() as batch:
    for idx, chunk in enumerate(chunks):
        batch.add_object(
            properties={
                "title": f"chunk_{idx+1}",
                "content": chunk
            },
            collection="Document"
        )
print("✅ Ingestion done.")
client.close()
print("🔒 Weaviate connection closed.")
