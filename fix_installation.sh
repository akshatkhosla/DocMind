#!/bin/bash

# Fix for anthropic/httpx compatibility issue

cd /Users/akshatkhosla/Downloads/DocMind

# Uninstall problematic packages
pip uninstall anthropic httpx -y

# Install compatible versions
pip install anthropic==0.41.1
pip install --no-deps httpx

# Clear Python cache
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete 2>/dev/null || true

echo "Installation complete. Run: python app.py"
