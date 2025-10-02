#!/bin/bash
# Startup script for MoDL Docker container
# Starts both Streamlit app and health check API

echo "Starting MoDL Application..."
echo "================================"

# Start health check API in background
echo "Starting health check API on port 8502..."
python health_api.py &
HEALTH_PID=$!
echo "Health API started (PID: $HEALTH_PID)"

# Give health API time to start
sleep 2

# Start Streamlit app in foreground
echo "Starting Streamlit app on port 8501..."
streamlit run app.py --server.address 0.0.0.0

# If Streamlit exits, kill health API
kill $HEALTH_PID 2>/dev/null
