@echo off
chcp 65001 >nul
cls
echo ================================================================
echo   🔫 SYSTÈME DE DÉTECTION D'ARMES EN TEMPS RÉEL
echo ================================================================
echo.
echo ✨ NOUVELLES FONCTIONNALITÉS :
echo    - Bip sonore lors de la détection
echo    - Ré-entraînement du modèle existant
echo    - Menu interactif complet
echo.
echo ================================================================
echo.
echo Lancement du menu interactif...
echo.
timeout /t 2 >nul

python menu.py

if errorlevel 1 (
    echo.
    echo ❌ Erreur lors du lancement du menu.
    echo.
    echo Solutions possibles :
    echo 1. Installez Python : https://www.python.org/
    echo 2. Installez les dépendances : pip install -r requirements.txt
    echo.
    pause
)

