# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['installer/setup_portable.py'],
    pathex=[],
    binaries=[],
    datas=[('audioenhancer', 'app_src'), ('app.ico', '.'), ('LICENSE', '.'), ('THIRD-PARTY-LICENSES.md', '.')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchaudio', 'PyQt5', 'numpy', 'scipy', 'librosa'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='AudioEnhancer_Setup',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['app.ico'],
)
