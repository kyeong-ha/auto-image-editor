# -*- mode: python ; coding: utf-8 -*-
# PyInstaller 빌드 설정: pyinstaller ScanCropper.spec --noconfirm
# 결과: dist/ScanCropper/ScanCropper.exe (폴더째 배포)

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# OCR 모델 파일(.onnx)과 설정 파일(.yaml)을 프로그램 안에 넣는다 → 인터넷 없이 동작
datas = collect_data_files("rapidocr")
hiddenimports = collect_submodules("rapidocr")

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "tools"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ScanCropper",
    console=False,
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name="ScanCropper",
)
