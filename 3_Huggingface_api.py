from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()

hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
if not hf_token:
    raise ValueError("HF token is not set. Add HF_TOKEN=your_token or HUGGINGFACEHUB_ACCESS_TOKEN=your_token in your .env file.")

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0.7,
    huggingfacehub_api_token=hf_token,
)       

llm = ChatHuggingFace(llm=llm)
result = llm.invoke("what is the capital of France?")

print(result.content)
