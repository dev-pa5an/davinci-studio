from dotenv import load_dotenv
load_dotenv()

from litellm import completion
from painter.config import LLM_MODEL, LLM_API_BASE, LLM_API_KEY

print("Model:", LLM_MODEL)
print("API Base:", LLM_API_BASE)
print("API Key loaded:", bool(LLM_API_KEY))

def test_connection():

    print("Sending request to LLM...", flush=True)

    try:
        response = completion(
            model=LLM_MODEL,
            api_base=LLM_API_BASE,
            api_key=LLM_API_KEY,
            messages=[
                {"role": "user", "content": "Say hello in one sentence."}
            ],
            timeout=30
        )

        print("LLM connection successful!")
        print("Response:", response.choices[0].message.content)

    except Exception as e:
        print("LLM connection failed:", str(e))


if __name__ == "__main__":
    test_connection()