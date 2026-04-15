import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "temperature": 70,
    "vibration": 40,
    "pressure": 25,
    "humidity": 35
}

response = requests.post(url, json=data)

print(response.json())