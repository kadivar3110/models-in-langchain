from langchain_openai import OpenAI
# openai is inherited from basellm class and ChatOpenAI is 
# inherited from Basechatmodel class and we can use the 
# methods of both the classes in the chat model.
from dotenv import load_dotenv

load_dotenv()

llm = OpenAI(model="gpt-3.5-turbo-instruct")
llm.invoke()

## using invoke method we are able to get the response from the 
# model and we can also pass the input to the model using the invoke method.

response = llm.invoke("What is the capital of France?")
print(response)

## in now days we are not use llm we are using the 
# chat model and the chat model is more powerful 
# than the llm and it can also understand the context of the conversation.

