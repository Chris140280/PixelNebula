; ============================================================================
; PixelNebula — Inno-Setup-Skript (Inno Setup 6)
;
; Kompilieren mit:  ISCC.exe PixelNebula.iss
; oder bequem:      build_setup.bat
;
; Voraussetzung: dist\PixelNebula.exe muss existieren (zuerst build_exe.bat).
; Das Setup installiert pro Benutzer (kein Admin noetig) nach
; %LocalAppData%\Programs\PixelNebula.
;
; Copyright (C) 2025  CHFDev - Christian Franke
; Lizenz: GNU General Public License v3.0
; ============================================================================

#define AppName "PixelNebula"
#define AppVersion "2.0.0"
#define AppPublisher "CHFDev - Christian Franke"
#define AppExeName "PixelNebula.exe"

[Setup]
AppId={{A7E3C9D2-4B18-4E6F-9A2C-1D5B8E7F3A64}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL=https://www.gnu.org/licenses/gpl-3.0.html
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
; Pro-Benutzer-Installation ohne Admin-Rechte ({autopf} = %LocalAppData%\Programs)
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=dist
OutputBaseFilename=PixelNebula-Setup-{#AppVersion}
SetupIconFile=assets\PixelNebula.ico
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppName} {#AppVersion}
LicenseFile=LICENSE
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
AllowNoIcons=yes

[Languages]
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\HANDBUCH.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\THIRD_PARTY_LICENSES.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{group}\Handbuch (HANDBUCH.md)"; Filename: "{app}\HANDBUCH.md"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
