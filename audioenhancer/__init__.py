"""AudioEnhancer - real-time AI/DSP audio restoration for Windows."""
__version__ = "2.0.1"


def _enable_asio() -> None:
    """Use sounddevice's ASIO-enabled PortAudio DLL when the PC has an ASIO
    driver. The choice is made when ``sounddevice`` is imported, so it has to
    happen here, before any submodule. Set AUDIOENHANCER_NO_ASIO=1 to opt out.
    """
    import os
    import sys
    if (sys.platform != "win32" or "sounddevice" in sys.modules
            or os.environ.get("AUDIOENHANCER_NO_ASIO")):
        return
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ASIO") as k:
            if winreg.QueryInfoKey(k)[0] > 0:
                os.environ.setdefault("SD_ENABLE_ASIO", "1")
    except OSError:
        pass                                   # no ASIO driver installed


_enable_asio()
