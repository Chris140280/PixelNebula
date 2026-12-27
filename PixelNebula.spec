# -*- mode: python ; coding: utf-8 -*-

# PixelNebula - Astrofotografie Stacking
# Copyright (C) 2025  CHFDev - Christian Franke
# Lizenz: GNU General Public License v3.0

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('assets/PixelNebula.ico', 'assets'),
        ('assets/dso_catalog.npz', 'assets'),
        ('LICENSE', '.'),
        ('HANDBUCH.md', '.'),
        ('THIRD_PARTY_LICENSES.md', '.'),
    ],
    hiddenimports=[
        'numpy',
        'cv2',
        'skimage',
        'skimage.feature',
        'skimage.transform',
        'scipy',
        'scipy.ndimage',
        'scipy.optimize',
        'astropy',
        'astropy.io',
        'astropy.io.fits',
        'PIL',
        'PIL.Image',
        'rawpy',
        'tkinter',
        'tkinter.ttk',
        'tkinter.filedialog',
        'tkinter.messagebox',
        'astroquery',
        'astroquery.gaia',
        'astroquery.query',
        'astroquery.utils',
        'astroquery.utils.tap',
        'astroquery.utils.tap.core',
        'requests',
        'gui.mask_dialog',
        'gui.help_dialog',
        'gui.astro_toolbox',
        'gui.platesolve_dialog',
        'gui.postprocessing_window',
        'gui.blink_dialog',
        'gui.fits_header_dialog',
        'gui.pcc_dialog',
        'core.pcc',
        'core.dso_catalog',
        'core.applog',
        '_version',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'matplotlib',
        'notebook',
        'jupyter',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='PixelNebula',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Kein Konsolenfenster bei GUI-App
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch='x64',
    codesign_identity=None,
    entitlements=None,
    icon='assets/PixelNebula.ico',
    version='version_info.txt',
)
