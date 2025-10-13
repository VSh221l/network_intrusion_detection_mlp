"""
mapping.py — модуль для сопоставления исходной метки (Label) с обобщённой категорией (Family).
"""
import pandas as pd


def map_attack_family(label: str) -> str:
    """
    Адаптивно сопоставляет исходную метку (Label) с обобщённой категорией (Family).

    Возвращает одно из:
    ['Normal','Web','BruteForce','DDoS','DoS','Botnet','Infiltration','Other'].
    """
    if pd.isna(label):
        return "Other"

    s = str(label).strip().lower()

    # # 1) Attempted -> Normal
    # if s.startswith("attempt") or "attempted" in s or "attempt " in s:
    #     return "Normal"

    # 2) Web-related (web/xss/sql/http/injection)
    web_keys = ("web attack", "web", "xss", "sql", "injection", "cross site", "cross-site")
    if any(k in s for k in web_keys):
        return "Web"

    # 3) BruteForce / SSH
    if any(k in s for k in ("ssh", "bruteforce", "brute-force")):
        return "BruteForce"

    # 4) DDoS (loic/hoic)
    if any(k in s for k in ("ddos", "loic", "hoic")):
        return "DDoS"

    # 5) DoS (но исключаем ddos)
    if "dos" in s and "ddos" not in s:
        return "DoS"

    # #4-5) DDoS (loic/hoic)
    # if any(k in s for k in ("ddos", "dos", "loic", "hoic")):
    #     return "DDoS/DoS"

    # 6) Botnet
    if any(k in s for k in ("botnet", "bot", "ares")):
        return "Botnet"

    # 7) Infiltration
    if any(k in s for k in ("infiltration", "infil", "nmap", "dropbox", "victim", "download")):
        return "Infiltration"

    # 8) Benign / Normal
    if "benign" in s or "normal" in s:
        return "Normal"

    # 9) Fallback
    return "Other"