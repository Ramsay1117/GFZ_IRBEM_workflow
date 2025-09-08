import requests
r = requests.get("https://sscweb.gsfc.nasa.gov/WS/sscr/2/observatories")
print(r.status_code, r.text)