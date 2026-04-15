from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

ebme = OpenAIEmbeddings(model="text_ebmeddings-3-large")

docu = [
    "rohit sharma is a indian cricketer, he is a right-handed batsman and a part-time bowler.",
    "Ronaldo is a portuguese footballer, he is a forward and one of the best footballers in the world.",
    "niraj chopra is a indian javelin thrower, he is the first indian to win a medal in athletics at the olympics.",
    "Virat Kohli is a indian cricketer, he is a right-handed batsman and a part-time bowler."
]
query = "who is the best footballer?"

docu_emb = ebme.embed_documents(docu)
query_emb = ebme.embed_u