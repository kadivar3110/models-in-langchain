from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# using dotenv to load the environment variables from 
# the .env file and we can use the environment variables 
# in our code and we can also use the environment 
# variables to store the API keys and other

load_dotenv()
# max_completion_tokens is used to limit the number of tokens in the response
chatmodel = ChatOpenAI(model='gpt-4', temperature=0.7, max_completion_tokens=10)

# number of temperature is hight then response will be a more creative 
# and random and if the temperature is low then 
# the response will be more deterministic and less creative. 

result = chatmodel.invoke('What is the capital of France?')
print(result)
## at here we receive many things in the response like the text and the tokens 
# and the usage and the model and the time taken to generate the response and 
# many more things.

print(result.content)
## if we want to get only the text from the response then we can use the content attribute