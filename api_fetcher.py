import json
from datetime import datetime
import requests


API_URL = "https://official-joke-api.appspot.com/random_joke"
OUTPUT_JSON = "api_output.json"
OUTPUT_TXT = "api_output.txt"


def main():
    # 1) Send a GET request to the API
    response = requests.get(API_URL, timeout=10)

    # 2) Check if request was successful
    response.raise_for_status()

    # 3) Convert response JSON to Python dict
    data = response.json()

    setup = data.get("setup", "")
    punchline = data.get("punchline", "")

    # 4) Print to screen
    print("Joke fetched successfully!")
    print("Setup:", setup)
    print("Punchline:", punchline)

    # 5) Save raw JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # 6) Save a readable text file
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("API FETCH REPORT\n")
        f.write("================\n")
        f.write(f"Time: {datetime.now()}\n")
        f.write(f"API URL: {API_URL}\n\n")
        f.write(f"Setup: {setup}\n")
        f.write(f"Punchline: {punchline}\n")

    print(f"\nSaved JSON to: {OUTPUT_JSON}")
    print(f"Saved text report to: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
