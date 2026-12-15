"""Windows toast notifications via WinRT, with a silent no-op fallback.

Uses a persistent tray-less toast through the WinRT ToastNotificationManager.
Any failure (missing WinRT, no AppUserModelID) degrades to a no-op so it can
never take down the audio app.
"""

from __future__ import annotations

APP_ID = "AudioEnhancer.RealtimeRestore"
_TEMPLATE = (
    '<toast><visual><binding template="ToastGeneric">'
    "<text>{title}</text><text>{msg}</text>"
    "</binding></visual></toast>"
)


def notify(title: str, msg: str) -> bool:
    try:
        from winrt.windows.ui.notifications import (
            ToastNotification, ToastNotificationManager)
        from winrt.windows.data.xml.dom import XmlDocument
        xml = XmlDocument()
        xml.load_xml(_TEMPLATE.format(title=_esc(title), msg=_esc(msg)))
        notifier = ToastNotificationManager.create_toast_notifier(APP_ID)
        notifier.show(ToastNotification(xml))
        return True
    except Exception:
        return False


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
