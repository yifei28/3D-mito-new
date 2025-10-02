# Health Check API Documentation

The MoDL application includes a comprehensive health check API that runs on port **8502** alongside the main Streamlit application.

## Overview

The health check API provides endpoints for:
- Docker health checks
- Kubernetes liveness/readiness probes
- Monitoring and alerting systems
- Application status verification

## Endpoints

### `GET /health`

Comprehensive health check that validates all critical components.

**Response Codes:**
- `200 OK`: Application is healthy
- `503 Service Unavailable`: Application has issues

**Response Body:**
```json
{
  "timestamp": "2025-10-01T12:00:00.000000",
  "status": "healthy",
  "checks": {
    "imports": {
      "status": "pass",
      "message": "All packages available"
    },
    "directories": {
      "status": "pass",
      "message": "Directories OK"
    },
    "model_files": {
      "status": "warn",
      "message": "Required model 'U-RNet+.hdf5' not found"
    }
  },
  "system": {
    "python_version": "3.10.0",
    "platform": "linux"
  }
}
```

**Check Status Values:**
- `pass`: Component is working correctly
- `warn`: Component has warnings but is functional
- `fail`: Component has critical issues

**Usage:**
```bash
curl http://localhost:8502/health
```

---

### `GET /ready`

Readiness probe to determine if the application can serve traffic.

**Response Codes:**
- `200 OK`: Application is ready
- `503 Service Unavailable`: Application is not ready

**Response Body (Ready):**
```json
{
  "status": "ready",
  "timestamp": "2025-10-01T12:00:00.000000"
}
```

**Response Body (Not Ready):**
```json
{
  "status": "not_ready",
  "timestamp": "2025-10-01T12:00:00.000000",
  "checks": {
    "imports": {
      "status": "fail",
      "message": "Missing packages: tensorflow"
    }
  }
}
```

**Usage:**
```bash
curl http://localhost:8502/ready
```

---

### `GET /live`

Liveness probe to verify the server is running.

**Response Codes:**
- `200 OK`: Server is alive

**Response Body:**
```json
{
  "status": "alive",
  "service": "modl-health-api"
}
```

**Usage:**
```bash
curl http://localhost:8502/live
```

---

### `GET /`

Root endpoint with API information.

**Response Body:**
```json
{
  "service": "MoDL Health Check API",
  "version": "1.0.0",
  "endpoints": {
    "/health": "Comprehensive health check",
    "/ready": "Readiness probe",
    "/live": "Liveness probe"
  }
}
```

## Command-Line Health Check

You can also run health checks from the command line without the API server:

```bash
# Human-readable output
python health_check.py

# JSON output
python health_check.py --json
```

**Example Output:**
```
============================================================
MoDL Health Check - 2025-10-01T12:00:00.000000
============================================================

Overall Status: HEALTHY

System Information:
  Python Version: 3.10.0
  Platform: linux

Component Checks:
  ✓ Imports: All packages available
  ✓ Directories: Directories OK
  ⚠ Model Files: Required model 'U-RNet+.hdf5' not found

============================================================
```

**Exit Codes:**
- `0`: Healthy
- `1`: Unhealthy

## Docker Integration

The Dockerfile includes a health check that uses the `/health` endpoint:

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8502/health || exit 1
```

**Parameters:**
- `interval`: Check every 30 seconds
- `timeout`: Timeout after 10 seconds
- `start-period`: Wait 30 seconds before first check
- `retries`: Mark as unhealthy after 3 consecutive failures

**Check Container Health:**
```bash
docker ps
# Look for "healthy" or "unhealthy" in STATUS column

# Detailed health status
docker inspect modl-mitochondrial-analysis | grep -A 10 Health
```

## Kubernetes Integration

Example Kubernetes probes configuration:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: modl-app
spec:
  containers:
  - name: modl
    image: modl:latest
    ports:
    - containerPort: 8501
    - containerPort: 8502
    livenessProbe:
      httpGet:
        path: /live
        port: 8502
      initialDelaySeconds: 30
      periodSeconds: 10
      timeoutSeconds: 5
      failureThreshold: 3
    readinessProbe:
      httpGet:
        path: /ready
        port: 8502
      initialDelaySeconds: 10
      periodSeconds: 5
      timeoutSeconds: 3
      failureThreshold: 3
```

## Monitoring Integration

### Prometheus

Example Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: 'modl-health'
    metrics_path: '/health'
    static_configs:
      - targets: ['localhost:8502']
```

### Grafana

Create alerts based on health status:

```promql
# Alert when application is unhealthy
health_status{service="modl"} != 1
```

### Nagios/Icinga

Example check command:

```bash
#!/bin/bash
RESPONSE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8502/health)
if [ "$RESPONSE" == "200" ]; then
    echo "OK - MoDL is healthy"
    exit 0
else
    echo "CRITICAL - MoDL health check failed (HTTP $RESPONSE)"
    exit 2
fi
```

## Troubleshooting

### Health Check Fails with Connection Refused

**Cause:** Health API not running

**Solution:**
```bash
# Check if container is running
docker ps -a

# Check logs
docker logs modl-mitochondrial-analysis

# Restart container
docker-compose restart
```

### Health Check Returns 503

**Cause:** One or more components are failing

**Solution:**
```bash
# Get detailed status
curl http://localhost:8502/health | jq

# Check specific component
curl http://localhost:8502/health | jq '.checks.imports'

# Run manual check
docker exec modl-mitochondrial-analysis python health_check.py
```

### Model Files Warning

**Cause:** `U-RNet+.hdf5` not found in `model/` directory

**Solution:**
1. Download model from Zenodo
2. Place in `./model/` directory
3. Restart container:
   ```bash
   docker-compose restart
   ```

This is a **warning**, not a **failure** - the application will still run and users can upload models via the UI.

## Development

### Running Health API Locally

```bash
# Install dependencies
pip install flask

# Run health API
python health_api.py

# Test endpoints
curl http://localhost:8502/health
```

### Adding New Checks

Edit `health_check.py` and add a new check function:

```python
def check_new_component():
    """Check a new component."""
    try:
        # Your check logic here
        return True, "Component OK"
    except Exception as e:
        return False, f"Component failed: {e}"

# Add to perform_health_check()
status, message = check_new_component()
checks["checks"]["new_component"] = {
    "status": "pass" if status else "fail",
    "message": message
}
```

## Security Considerations

- The health API runs on a separate port (8502) from the main application
- No authentication is required (by design, for Docker/K8s health checks)
- Do not expose port 8502 to the public internet in production
- Use firewall rules to restrict access to monitoring systems only

## Performance

- Health checks are lightweight and fast (<100ms typically)
- No impact on main application performance
- Safe to run frequently (every 10-30 seconds)

## License

Same as the main MoDL project.
