"""
Health Check API Server for MoDL Application

A lightweight Flask server that provides health check endpoints
for monitoring and Docker health checks.

Runs on port 8502 (separate from Streamlit on 8501)
"""

from flask import Flask, jsonify
import sys
import os

# Import health check logic
from health_check import perform_health_check

app = Flask(__name__)

@app.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint for Docker and monitoring.

    Returns:
        JSON with health status and component checks
        HTTP 200 if healthy
        HTTP 503 if unhealthy
    """
    result = perform_health_check()

    status_code = 200 if result['status'] == 'healthy' else 503

    return jsonify(result), status_code

@app.route('/ready', methods=['GET'])
def ready():
    """
    Readiness probe endpoint.

    Checks if the application is ready to serve traffic.
    """
    result = perform_health_check()

    # Consider ready if basic checks pass (even without model files)
    basic_checks_pass = all(
        check['status'] in ['pass', 'warn']
        for check in result['checks'].values()
    )

    if basic_checks_pass:
        return jsonify({
            "status": "ready",
            "timestamp": result['timestamp']
        }), 200
    else:
        return jsonify({
            "status": "not_ready",
            "timestamp": result['timestamp'],
            "checks": result['checks']
        }), 503

@app.route('/live', methods=['GET'])
def live():
    """
    Liveness probe endpoint.

    Simple check that the server is running.
    """
    return jsonify({
        "status": "alive",
        "service": "modl-health-api"
    }), 200

@app.route('/', methods=['GET'])
def root():
    """Root endpoint with API information."""
    return jsonify({
        "service": "MoDL Health Check API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Comprehensive health check",
            "/ready": "Readiness probe",
            "/live": "Liveness probe"
        }
    }), 200

if __name__ == '__main__':
    port = int(os.environ.get('HEALTH_PORT', 8502))
    app.run(host='0.0.0.0', port=port, debug=False)
