# Activate venv and start the Streamlit dashboard
& "$PSScriptRoot\venv\Scripts\Activate.ps1"
Set-Location $PSScriptRoot
streamlit run dashboard.py