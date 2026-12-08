
#!/bin/bash

set -e

echo "Setting up DaVinci Studio..."

# Create directories
mkdir -p painter paintings tests

# Create files if they don't already exist
touch \
    .env \
    .env.example \
    app.py \
    README.md \
    requirements.txt \
    requirements-dev.txt \
    run.py

echo "Project structure created successfully!"
