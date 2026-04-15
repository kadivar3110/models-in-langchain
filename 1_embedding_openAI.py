from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import os

load_dotenv()

text = "Hello, my dog is cute"
openai_api_key = os.getenv("OPENAI_API_KEY", "")

if openai_api_key and "your_api_key_here" not in openai_api_key:
	embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=32)
	result = embeddings.embed_query(text)
else:
	hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
	if not hf_token:
		raise ValueError("Set OPENAI_API_KEY or HF_TOKEN/HUGGINGFACEHUB_ACCESS_TOKEN in .env.")
	print("OPENAI_API_KEY is missing/placeholder. Using Hugging Face Inference API fallback.")
	client = InferenceClient(api_key=hf_token)
	result = client.feature_extraction(text, model="sentence-transformers/all-MiniLM-L6-v2")
	if hasattr(result, "tolist"):
		result = result.tolist()

print(str(result))