import urllib.request
import urllib.parse
import json
import time

BASE_URL = "http://localhost:8000"

def test_endpoint(name, path, method="GET", data=None, headers=None, file_path=None):
    print(f"\\n--- Testing {name} ---")
    url = f"{BASE_URL}{path}"
    print(f"{method} {url}")
    
    try:
        if file_path:
            # Simple multipart/form-data upload using requests would be easier, 
            # but we can do it with urllib or just use powershell/curl in the next step if this fails.
            # Let's try basic urllib first for GETs. For file upload we might just use curl.
            pass
        
        req = urllib.request.Request(url, method=method)
        if headers:
            for k, v in headers.items():
                req.add_header(k, v)
        if data:
            req.data = data
            
        with urllib.request.urlopen(req) as response:
            result = response.read().decode('utf-8')
            print("Status:", response.status)
            print("Response:", json.dumps(json.loads(result), indent=2))
            return True
    except Exception as e:
        print("Error:", e)
        if hasattr(e, 'read'):
            print("Body:", e.read().decode('utf-8'))
        return False

print("Waiting for server to start...")
time.sleep(2)

test_endpoint("Health Check", "/api/health")
test_endpoint("Sensors Current", "/api/sensors/current")
test_endpoint("Irrigation Recommendation", "/api/irrigation/recommendation")
test_endpoint("Dashboard Summary", "/api/dashboard/summary")
