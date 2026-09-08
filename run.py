import subprocess
import sys
import time
import socket
import os

def kill_process_on_port(port):
    """Releases port if currently occupied by a previous process on Windows."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(('localhost', port)) == 0:
            print(f"⚠️ Port {port} is currently busy. Releasing port {port}...")
            try:
                # Find PID using port on Windows
                res = subprocess.check_output(f'netstat -ano | findstr :{port}', shell=True, text=True)
                lines = [line.strip() for line in res.strip().split('\n') if 'LISTENING' in line]
                for line in lines:
                    parts = line.split()
                    pid = parts[-1]
                    if pid and pid != '0':
                        subprocess.run(f'taskkill /F /PID {pid}', shell=True, capture_output=True)
                        print(f"   Cleared process PID {pid} bound to port {port}")
                time.sleep(1)
            except Exception as e:
                print(f"   Could not automatically release port {port}: {e}")

def main():
    print("=" * 70)
    print("🚀 Starting AI-Powered E-Commerce Customer Intelligence System...")
    print("=" * 70)
    
    # 1. Clear ports if still occupied by previous runs
    kill_process_on_port(8000)
    kill_process_on_port(8501)
    
    # Detect Python executable
    venv_python = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")
    python_cmd = venv_python if os.path.exists(venv_python) else sys.executable
    
    # 2. Start FastAPI server
    print("\n⚡ Starting FastAPI server on http://localhost:8000 ...")
    api_process = subprocess.Popen(
        [python_cmd, "-m", "uvicorn", "src.api.main:app", "--reload", "--host", "0.0.0.0", "--port", "8000"]
    )
    
    time.sleep(2)  # Short delay for API startup
    
    # 3. Start Streamlit Dashboard
    print("📊 Starting Streamlit Dashboard on http://localhost:8501 ...")
    dash_process = subprocess.Popen(
        [python_cmd, "-m", "streamlit", "run", "dashboard/app.py", "--server.port", "8501"]
    )
    
    print("\n" + "=" * 70)
    print("✅ Everything is running successfully!")
    print("   • 🔌 Backend API Docs: http://localhost:8000/docs")
    print("   • 📊 Streamlit Dashboard: http://localhost:8501")
    print("   • ⏹️  Press Ctrl+C to stop all services")
    print("=" * 70 + "\n")
    
    try:
        api_process.wait()
        dash_process.wait()
    except KeyboardInterrupt:
        print("\n🛑 Stopping all services...")
        api_process.terminate()
        dash_process.terminate()
        print("✅ Shutdown complete.")

if __name__ == "__main__":
    main()
