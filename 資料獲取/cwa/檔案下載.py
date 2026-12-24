import requests

files_to_download = {
    "E-A0073-002_歷史地震目錄.zip": "https://opendata.cwa.gov.tw/fileapi/v1/opendataapi/E-A0073-002?Authorization=CWA-6096B7FA-48F2-4B95-8FDF-BD8A64E26C71&downloadType=WEB&format=ZIP",
    "E-A0073-001_本年度地震目錄.json": "https://opendata.cwa.gov.tw/fileapi/v1/opendataapi/E-A0073-001?Authorization=CWA-6096B7FA-48F2-4B95-8FDF-BD8A64E26C71&downloadType=WEB&format=JSON"
}

for filename, url in files_to_download.items():
    print(f"下載: {filename} ...")
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()  
            
            with open(filename, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        
        print(f"下載完成：{filename}")
    except requests.exceptions.RequestException as e:
        print(f"下載失敗 ({filename})：{e}")
