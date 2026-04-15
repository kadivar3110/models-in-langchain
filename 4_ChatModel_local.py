from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from dotenv import load_dotenv

llm = HuggingFacePipeline (
    model_id='Qwen/Qwen2.5-7B-Instruct',
    task='text-generation',
    temperature=0.7,
    pipeline_kwargs={'max_new_tokens': 10})

model = ChatHuggingFace(llm=llm)
result = model.invoke("what is the capital of France?")
print(result.content)