@echo off
echo ========================================
echo  Initializing Git Repository
echo ========================================

git init
git add .
git commit -m "Initial project structure"

echo.
echo Now run these commands to connect to GitHub:
echo.
echo   git remote add origin https://github.com/tobial93/world-cup-2026.git
echo   git branch -M main
echo   git push -u origin main
echo.
pause
