import requests


def main():
    """Send GET and POST requests to the running local API."""
    url = "http://127.0.0.1:8000"

    response = requests.get(f"{url}/", timeout=30)
    print(f"GET Status Code: {response.status_code}")
    response.raise_for_status()
    print(f"Welcome Message: {response.json()['message']}")

    data = {
        "age": 37,
        "workclass": "Private",
        "fnlgt": 178356,
        "education": "HS-grad",
        "education-num": 10,
        "marital-status": "Married-civ-spouse",
        "occupation": "Prof-specialty",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 40,
        "native-country": "United-States",
    }

    response = requests.post(
        f"{url}/data/",
        json=data,
        timeout=30,
    )
    print(f"POST Status Code: {response.status_code}")
    response.raise_for_status()
    print(f"Result: {response.json()['result']}")


if __name__ == "__main__":
    main()
