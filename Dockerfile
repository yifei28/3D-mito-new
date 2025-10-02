# Use Python 3.10 base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for OpenCV and scientific libraries
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directories for data persistence
RUN mkdir -p streamlit_results/images \
    && mkdir -p temp \
    && mkdir -p model \
    && mkdir -p .streamlit

# Create Streamlit config file
RUN echo '[server]\n\
headless = true\n\
port = 8501\n\
enableCORS = false\n\
enableXsrfProtection = false\n\
\n\
[browser]\n\
gatherUsageStats = false\n\
\n\
[theme]\n\
primaryColor = "#FF4B4B"\n\
backgroundColor = "#FFFFFF"\n\
secondaryBackgroundColor = "#F0F2F6"\n\
textColor = "#262730"\n\
font = "sans serif"' > .streamlit/config.toml

# Create startup script directly to avoid line ending issues
RUN printf '#!/bin/bash\n\
echo "Starting MoDL Application..."\n\
echo "================================"\n\
echo "Starting health check API on port 8502..."\n\
python health_api.py &\n\
HEALTH_PID=$!\n\
echo "Health API started (PID: $HEALTH_PID)"\n\
sleep 2\n\
echo "Starting Streamlit app on port 8501..."\n\
streamlit run app.py --server.address 0.0.0.0\n\
kill $HEALTH_PID 2>/dev/null\n' > /app/start.sh && chmod +x /app/start.sh

# Expose Streamlit port and health API port
EXPOSE 8501 8502

# Health check using custom health API
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8502/health || exit 1

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV HEALTH_PORT=8502

# Run startup script (starts both Streamlit and health API)
CMD ["/app/start.sh"]
