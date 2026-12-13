"""Read the official feed with Windows TLS and system proxy settings."""
import ctypes as ct
import json
from contextlib import ExitStack
from ctypes.wintypes import DWORD, HANDLE, LPCWSTR

from .updater import API_URL, SOURCE_PAGE_URL, USER_AGENT


def fetch(url):
    if not url.startswith(API_URL + "?"):
        raise ValueError("无效的数据源")
    api = ct.WinDLL("wininet", use_last_error=True)
    api.InternetOpenW.argtypes = [LPCWSTR, DWORD, LPCWSTR, LPCWSTR, DWORD]
    api.InternetOpenW.restype = HANDLE
    api.InternetOpenUrlW.argtypes = [HANDLE, LPCWSTR, LPCWSTR, DWORD, DWORD, ct.c_size_t]
    api.InternetOpenUrlW.restype = HANDLE
    api.InternetCloseHandle.argtypes = [HANDLE]
    api.InternetSetOptionW.argtypes = [HANDLE, DWORD, ct.c_void_p, DWORD]
    api.InternetReadFile.argtypes = [HANDLE, ct.c_void_p, DWORD, ct.POINTER(DWORD)]
    api.HttpQueryInfoW.argtypes = [HANDLE, DWORD, ct.c_void_p, ct.POINTER(DWORD), ct.c_void_p]

    def check(value):
        if not value:
            raise ct.WinError(ct.get_last_error())
        return value

    with ExitStack() as stack:
        session = check(api.InternetOpenW(USER_AGENT, 0, None, None, 0))
        stack.callback(api.InternetCloseHandle, session)
        timeout = DWORD(8000)
        for option in (2, 5, 6):  # connect, send, receive
            check(api.InternetSetOptionW(session, option, ct.byref(timeout), ct.sizeof(timeout)))
        headers = f"Accept: application/json\r\nReferer: {SOURCE_PAGE_URL}\r\n"
        # Reload, no cache writes, no redirects, no cookies and no interactive prompts.
        flags = 0x80000000 | 0x04000000 | 0x00200000 | 0x00080000 | 0x00000200
        request = check(api.InternetOpenUrlW(session, url, headers, len(headers), flags, 0))
        stack.callback(api.InternetCloseHandle, request)
        status, size = DWORD(), DWORD(4)
        check(api.HttpQueryInfoW(request, 19 | 0x20000000, ct.byref(status), ct.byref(size), None))
        if status.value != 200:
            raise OSError(f"HTTP {status.value}")
        buf, count = ct.create_string_buffer(16384), DWORD()
        raw = bytearray()
        while len(raw) < 4_000_000:
            check(api.InternetReadFile(request, buf, len(buf), ct.byref(count)))
            if count.value == 0:
                return json.loads(raw.decode("utf-8-sig"))
            raw.extend(buf.raw[:count.value])
        raise ValueError("响应过大")
