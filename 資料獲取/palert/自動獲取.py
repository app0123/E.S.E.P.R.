from datetime import date
import json
import os
import shutil
import sys
import time
from pathlib import Path

try:
    from curl_cffi import requests as req_lib
    USE_CURL_CFFI = True
except ImportError:
    import requests as req_lib
    USE_CURL_CFFI = False

API_URL = "https://palert.earth.sinica.edu.tw/graphql/"

BASE_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
    "Content-Type": "application/json",
    "Origin": "https://palert.earth.sinica.edu.tw",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 16; Pixel 10) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36"
    ),
    "sec-ch-ua": '"Google Chrome";v="159", "Not/A)Brand";v="8", "Chromium";v="159"',
    "sec-ch-ua-mobile": "?1",
    "sec-ch-ua-platform": '"Android"',
}

EVENT_LIST_QUERY = """query ($date: [Date!], $depth: [Float!], $ml: [Float!], $dateTime: DateTime, $needHaspga: Boolean!) {
  eventList(
    QueryEvent: {depth: $depth, date: $date, ml: $ml, dateTime: $dateTime}
    needHaspga: $needHaspga
  ) {
    DateUTC
    Depth
    Latitude
    Longitude
    ML
    hasPGA @include(if: $needHaspga)
  }
}"""

PGA_LIST_QUERY = """query ($staCode: String, $event: DateTime) {
  PGAList(event: $event, staCode: $staCode) {
    az
    event
    dist
    staCode
    pga
    pgv
  }
}"""

# ===================== 設定 ====================
DATE_RANGE = [
    "2012-04-27",
    date.today().isoformat(),
]                                # 起始日期 (2012-04-27) ~ 結束日期 (現今)
ML_RANGE = [0, 10]               # 規模範圍
DEPTH_RANGE = [0, 1000]          # 深度範圍
REQUEST_DELAY = 0.5              # 每事件間隔秒數
# ===============================================

# 網路下載量
TOTAL_DOWNLOAD_BYTES = 0
LAST_LINE_LEN = 0


def format_bytes(num_bytes: int | float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(max(0, num_bytes))
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
        size /= 1024
    return f"{size:.1f}TB"


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds == float("inf"):
        return "--:--"
    total_sec = int(round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def render_progress_bar(current: int, total: int, width: int = 16) -> str:
    if total <= 0:
        return f"[{'-' * width}] 0.0%"
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(round(ratio * width))
    bar = "=" * filled + "-" * (width - filled)
    return f"[{bar}] {ratio * 100:4.1f}%"


def print_single_line(text: str, newline: bool = False) -> None:
    global LAST_LINE_LEN
    cols = shutil.get_terminal_size(fallback=(120, 24)).columns
    usable = max(cols - 2, 20)
    clipped = text[:usable]
    pad = " " * max(LAST_LINE_LEN - len(clipped), 0)
    sys.stdout.write(f"\r{clipped}{pad}")
    if newline:
        sys.stdout.write("\n")
        LAST_LINE_LEN = 0
    else:
        LAST_LINE_LEN = len(clipped)
    sys.stdout.flush()


def atomic_write_json(target_path: Path, data: dict | list) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    os.replace(tmp_path, target_path)


def graphql_post(query: str, variables: dict, referer: str) -> dict:
    global TOTAL_DOWNLOAD_BYTES
    headers = {**BASE_HEADERS, "Referer": referer}
    payload = {"query": query, "variables": variables}
    kwargs = {"headers": headers, "json": payload, "timeout": 20}
    if USE_CURL_CFFI:
        kwargs["impersonate"] = "chrome"

    resp = req_lib.post(API_URL, **kwargs)
    resp.raise_for_status()
    raw_content = getattr(resp, "content", None)
    if raw_content is not None:
        TOTAL_DOWNLOAD_BYTES += len(raw_content)
    else:
        TOTAL_DOWNLOAD_BYTES += len(resp.text.encode("utf-8"))
    return resp.json()


def fetch_event_list() -> list[dict]:
    variables = {
        "date": DATE_RANGE,
        "ml": ML_RANGE,
        "depth": DEPTH_RANGE,
        "needHaspga": True,
    }
    data = graphql_post(
        EVENT_LIST_QUERY,
        variables,
        referer="https://palert.earth.sinica.edu.tw/database",
    )
    return data.get("data", {}).get("eventList", [])


def fetch_event_pga(event_time: str) -> list[dict]:
    variables = {"event": event_time}
    data = graphql_post(
        PGA_LIST_QUERY,
        variables,
        referer="https://palert.earth.sinica.edu.tw/database/download",
    )
    return data.get("data", {}).get("PGAList", [])


def main():
    base_dir = Path(__file__).resolve().parent
    events_dir = base_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    mode = "curl_cffi (Chrome)" if USE_CURL_CFFI else "requests"
    print_single_line(f"獲取事件清單 ({DATE_RANGE[0]}~{DATE_RANGE[1]})...")

    try:
        events = fetch_event_list()
    except Exception as e:
        print_single_line(f"無法取得事件清單：{e}", newline=True)
        return

    # 儲存事件總表
    atomic_write_json(base_dir / "event_list.json", events)
    total = len(events)
    print_single_line(
        f"事件清單完成：{total} 筆 | 已下載：{format_bytes(TOTAL_DOWNLOAD_BYTES)}",
        newline=True,
    )

    downloaded = 0
    skipped = 0
    no_pga = 0
    failed = 0
    loop_start = time.monotonic()
    net_start: float | None = None

    def show_line(idx: int, tag: str, ev_time: str) -> None:
        elapsed = max(time.monotonic() - loop_start, 1e-6)
        eta = (elapsed / idx) * (total - idx)
        if net_start is not None and TOTAL_DOWNLOAD_BYTES > 0:
            speed_str = f"{format_bytes(TOTAL_DOWNLOAD_BYTES / max(time.monotonic() - net_start, 1e-6))}/s"
        else:
            speed_str = "0.0B/s"
        bar = render_progress_bar(idx, total)
        line = (
            f"{bar} {idx}/{total} | {tag} {ev_time} | "
            f"DL:{format_bytes(TOTAL_DOWNLOAD_BYTES)} ({speed_str}) | ETA:{format_duration(eta)}"
        )
        print_single_line(line)

    try:
        for idx, ev in enumerate(events, start=1):
            ev_time = ev.get("DateUTC")
            if not ev_time:
                continue

            if ev.get("hasPGA") is False:
                no_pga += 1
                show_line(idx, "無PGA", ev_time)
                continue

            safe_name = ev_time.replace(":", "-")
            out_file = events_dir / f"{safe_name}.json"

            if out_file.exists():
                skipped += 1
                show_line(idx, "跳過", ev_time)
                continue

            show_line(idx, "下載", ev_time)
            try:
                if net_start is None:
                    net_start = time.monotonic()
                pga_list = fetch_event_pga(ev_time)
                event_payload = {
                    "event_info": ev,
                    "station_count": len(pga_list),
                    "PGAList": pga_list,
                }
                atomic_write_json(out_file, event_payload)
                downloaded += 1
                show_line(idx, "完成", ev_time)
                time.sleep(REQUEST_DELAY)
            except Exception as e:
                failed += 1
                print_single_line(f"({idx}/{total}) {ev_time} 下載失敗：{e}", newline=True)
    except KeyboardInterrupt:
        print_single_line(
            f"中斷 新:{downloaded} 跳:{skipped} 無PGA:{no_pga} 敗:{failed} | "
            f"DL:{format_bytes(TOTAL_DOWNLOAD_BYTES)}",
            newline=True,
        )
        return

    total_elapsed = time.monotonic() - loop_start
    print_single_line(
        f"{render_progress_bar(total, total)} 新:{downloaded} 跳:{skipped} 無PGA:{no_pga} 敗:{failed} | "
        f"DL:{format_bytes(TOTAL_DOWNLOAD_BYTES)} | 耗時:{format_duration(total_elapsed)}",
        newline=True,
    )


if __name__ == "__main__":
    main()
