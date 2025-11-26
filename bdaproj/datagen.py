import requests, json

symbol = "AAPL"
url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range=1d"

resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
data = resp.json()

# Extract a few key fields for readability
meta = data["chart"]["result"][0]["meta"]
timestamps = data["chart"]["result"][0]["timestamp"]
closes = data["chart"]["result"][0]["indicators"]["quote"][0]["close"]

records = []
for t, c in zip(timestamps, closes):
    records.append({"symbol": symbol, "timestamp": t, "price": c})

# Write a small JSON sample file
with open("sample_stock_data.json", "w") as f:
    json.dump(records[:20000], f, indent=2)

print("Saved 20 records to sample_stock_data.json")
