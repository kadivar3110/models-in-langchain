from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

result = embedding.embed_query("Hello, my dog is cute")
print(f"Embedding size: {len(result)}")
print(f"First 8 values: {result[:8]}")