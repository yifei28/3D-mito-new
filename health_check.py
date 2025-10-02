"""
Health Check API for MoDL Application

Provides a simple HTTP endpoint for Docker health checks and monitoring.
Can be run alongside the Streamlit app or accessed via curl.
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import json

def check_model_files():
    """Check if required model files exist."""
    model_dir = Path(__file__).parent / "model"
    required_model = "U-RNet+.hdf5"

    if not model_dir.exists():
        return False, "Model directory not found"

    model_path = model_dir / required_model
    if not model_path.exists():
        return False, f"Required model '{required_model}' not found"

    return True, "Model files OK"

def check_directories():
    """Check if required directories exist and are writable."""
    base_dir = Path(__file__).parent
    required_dirs = [
        "streamlit_results",
        "temp",
        "core"
    ]

    for dir_name in required_dirs:
        dir_path = base_dir / dir_name

        # Check existence
        if not dir_path.exists():
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                return False, f"Cannot create directory '{dir_name}': {e}"

        # Check writability
        if not os.access(dir_path, os.W_OK):
            return False, f"Directory '{dir_name}' is not writable"

    return True, "Directories OK"

def check_imports():
    """Check if critical Python packages can be imported."""
    critical_packages = [
        "streamlit",
        "tensorflow",
        "numpy",
        "pandas",
        "tifffile",
        "plotly",
        "skimage",
        "scipy",
        "skan"
    ]

    missing = []
    for package in critical_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if missing:
        return False, f"Missing packages: {', '.join(missing)}"

    return True, "All packages available"

def perform_health_check():
    """Perform comprehensive health check."""
    checks = {
        "timestamp": datetime.now().isoformat(),
        "status": "healthy",
        "checks": {}
    }

    # Check imports
    status, message = check_imports()
    checks["checks"]["imports"] = {
        "status": "pass" if status else "fail",
        "message": message
    }
    if not status:
        checks["status"] = "unhealthy"

    # Check directories
    status, message = check_directories()
    checks["checks"]["directories"] = {
        "status": "pass" if status else "fail",
        "message": message
    }
    if not status:
        checks["status"] = "unhealthy"

    # Check model files
    status, message = check_model_files()
    checks["checks"]["model_files"] = {
        "status": "pass" if status else "warn",  # Warning, not failure
        "message": message
    }
    # Don't mark as unhealthy for missing models - they can be uploaded later

    # System info
    checks["system"] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform
    }

    return checks

def print_health_status():
    """Print health check results in human-readable format."""
    result = perform_health_check()

    print(f"\n{'='*60}")
    print(f"MoDL Health Check - {result['timestamp']}")
    print(f"{'='*60}\n")
    print(f"Overall Status: {result['status'].upper()}")
    print(f"\nSystem Information:")
    print(f"  Python Version: {result['system']['python_version']}")
    print(f"  Platform: {result['system']['platform']}")
    print(f"\nComponent Checks:")

    for check_name, check_result in result['checks'].items():
        status_symbol = "✓" if check_result['status'] == "pass" else ("⚠" if check_result['status'] == "warn" else "✗")
        print(f"  {status_symbol} {check_name.replace('_', ' ').title()}: {check_result['message']}")

    print(f"\n{'='*60}\n")

    # Return exit code (0 = healthy, 1 = unhealthy)
    return 0 if result['status'] == "healthy" else 1

def print_json_status():
    """Print health check results in JSON format."""
    result = perform_health_check()
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == "healthy" else 1

if __name__ == "__main__":
    # Check if JSON output requested
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        exit_code = print_json_status()
    else:
        exit_code = print_health_status()

    sys.exit(exit_code)
