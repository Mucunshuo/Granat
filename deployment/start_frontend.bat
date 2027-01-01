@echo off
chcp 65001 >nul

echo ==========================================
echo 启动GRPO微调模型前端服务
echo ==========================================

REM 检查是否在正确的目录
if not exist "frontend\index.html" (
    echo 错误: 请在项目根目录运行此脚本
    pause
    exit /b 1
)

REM 前端为纯静态站点，直接用 Python HTTP 服务器提供
echo 使用Python HTTP服务器启动...
python -m http.server 3000 --directory frontend

echo 前端服务地址: http://localhost:3000
echo 按 Ctrl+C 停止服务
echo ==========================================

pause
