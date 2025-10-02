# Docker Deployment Guide for MoDL

This guide explains how to deploy the MoDL (Mitochondrial Deep Learning) application using Docker and Docker Compose.

## Prerequisites

- Docker Engine 20.10+ installed
- Docker Compose 2.0+ installed
- At least 8GB RAM available
- 10GB free disk space

## Quick Start

### 1. Build and Run

```bash
# Build and start the container
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the container
docker-compose down
```

### 2. Access the Application

Open your browser and navigate to:
```
http://localhost:8501  # Main Streamlit application
http://localhost:8502  # Health check API
```

### 3. Health Check Endpoints

The application provides several health check endpoints:

```bash
# Comprehensive health check
curl http://localhost:8502/health

# Readiness probe (is app ready to serve traffic?)
curl http://localhost:8502/ready

# Liveness probe (is app running?)
curl http://localhost:8502/live
```

Example health check response:
```json
{
  "timestamp": "2025-10-01T12:00:00",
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
      "message": "Model files OK"
    }
  },
  "system": {
    "python_version": "3.10.0",
    "platform": "linux"
  }
}
```

## Configuration

### Port Configuration

By default, the application uses two ports:
- **8501**: Streamlit web interface
- **8502**: Health check API

To change ports, edit `docker-compose.yml`:

```yaml
ports:
  - "YOUR_STREAMLIT_PORT:8501"  # Main application
  - "YOUR_HEALTH_PORT:8502"     # Health check API
```

### Resource Limits

Adjust CPU and memory limits in `docker-compose.yml`:

```yaml
deploy:
  resources:
    limits:
      cpus: '4'      # Maximum CPU cores
      memory: 8G     # Maximum memory
    reservations:
      cpus: '2'      # Minimum CPU cores
      memory: 4G     # Minimum memory
```

### Volume Mounts

The following directories are mounted for data persistence:

| Host Path | Container Path | Purpose |
|-----------|----------------|---------|
| `./model` | `/app/model` | Pre-trained model files |
| `./streamlit_results` | `/app/streamlit_results` | Analysis results |
| `./temp` | `/app/temp` | Temporary files |
| `./test` | `/app/test` | Test images (read-only) |
| `./testraw` | `/app/testraw` | Raw test images (read-only) |

## Model Setup

**IMPORTANT**: Before running the container, ensure you have the model files:

1. Download `U-RNet+.hdf5` from the project's Zenodo repository
2. Place it in the `./model/` directory:
   ```bash
   mkdir -p model
   # Copy U-RNet+.hdf5 to ./model/
   ```

3. (Optional) For function prediction, add cell-specific models:
   ```bash
   model/
   ├── U-RNet+.hdf5
   ├── HeLa/
   ├── HepG2/
   ├── U87/
   ├── L02/
   └── 143B/
   ```

## Development Mode

To enable hot-reload for development, uncomment these lines in `docker-compose.yml`:

```yaml
volumes:
  - ./app.py:/app/app.py
  - ./core:/app/core
```

Then restart:
```bash
docker-compose restart
```

## Useful Commands

### View Logs
```bash
# All logs
docker-compose logs -f

# Last 100 lines
docker-compose logs --tail=100
```

### Execute Commands Inside Container
```bash
# Open shell
docker-compose exec modl-app bash

# Run Python script
docker-compose exec modl-app python check_tiff_structure.py
```

### Restart Service
```bash
docker-compose restart
```

### Rebuild After Code Changes
```bash
docker-compose up -d --build
```

### Clean Up
```bash
# Stop and remove containers
docker-compose down

# Remove containers and volumes
docker-compose down -v

# Remove containers, volumes, and images
docker-compose down -v --rmi all
```

## Troubleshooting

### Container Won't Start

Check logs:
```bash
docker-compose logs
```

Common issues:
- **Port already in use**: Change port in `docker-compose.yml`
- **Out of memory**: Increase Docker memory limit in Docker Desktop settings
- **Model file missing**: Ensure `U-RNet+.hdf5` is in `./model/`

### Slow Performance

1. Increase resource limits in `docker-compose.yml`
2. Check Docker Desktop resource settings
3. Consider using GPU support (requires NVIDIA Docker)

### Permission Errors

On Linux, fix volume permissions:
```bash
sudo chown -R $USER:$USER streamlit_results temp
```

### Health Check Failing

Wait 60 seconds after startup (defined in `start_period`). If still failing:
```bash
docker-compose exec modl-app curl http://localhost:8501/_stcore/health
```

## GPU Support (Optional)

To enable GPU acceleration for TensorFlow:

1. Install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

2. Modify `docker-compose.yml`:
```yaml
services:
  modl-app:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

3. Use GPU-enabled base image in `Dockerfile`:
```dockerfile
FROM tensorflow/tensorflow:2.15.0-gpu
```

4. Rebuild:
```bash
docker-compose up -d --build
```

## Production Deployment

For production deployment:

1. **Use reverse proxy** (nginx/traefik) for HTTPS
2. **Enable authentication** (add auth middleware)
3. **Set up backups** for `streamlit_results/` and `model/`
4. **Monitor resources** (CPU, memory, disk)
5. **Configure logging** to external service

Example nginx configuration:
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Environment Variables

Available environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PYTHONUNBUFFERED` | `1` | Disable Python output buffering |
| `TF_CPP_MIN_LOG_LEVEL` | `2` | TensorFlow logging level (0-3) |
| `STREAMLIT_SERVER_HEADLESS` | `true` | Run in headless mode |
| `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | `false` | Disable usage stats |

## Support

For issues or questions:
- Check logs: `docker-compose logs`
- Review [GitHub Issues](https://github.com/your-repo/issues)
- Consult main README.md

## License

Same as the main MoDL project.
