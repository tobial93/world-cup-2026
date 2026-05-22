@echo off
echo ========================================
echo  World Cup 2026 Prediction - Setup
echo ========================================

:: Create virtual environment
echo Creating virtual environment...
python -m venv venv

:: Activate it
echo Activating virtual environment...
call venv\Scripts\activate.bat

:: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

:: Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

:: Create .env file if it doesn't exist
if not exist .env (
    echo Creating .env file...
    copy .env.example .env
    echo Please fill in your API keys in the .env file!
)

echo.
echo ========================================
echo  Setup complete!
echo  Next steps:
echo  1. Fill in your API keys in .env
echo  2. Run: venv\Scripts\activate.bat
echo  3. Open PyCharm and set interpreter to venv\Scripts\python.exe
echo ========================================
pause
