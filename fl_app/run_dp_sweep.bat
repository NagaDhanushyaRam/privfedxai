@echo off
setlocal
pushd "%~dp0.." || exit /b 1
python -m src.federated.run_sweep
set "sweep_status=%errorlevel%"
popd
exit /b %sweep_status%
