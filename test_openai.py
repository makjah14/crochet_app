from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()  # load .env file

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "Write a short crochet pattern for a small flower."}
    ]
)

print(response.choices[0].message.content)
