#!/bin/bash
# Script de despliegue automatizado
echo "Iniciando despliegue de Servicios de Adopción de Mascotas..."
cd docker
docker-compose up --build -d
echo "✅ Despliegue completado!"
echo "👉 API disponible en: http://localhost:8000"
echo "👉 Dashboard disponible en: http://localhost:8501"