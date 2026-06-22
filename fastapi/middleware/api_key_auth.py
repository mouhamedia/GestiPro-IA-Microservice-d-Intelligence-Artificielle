"""
Middleware d'authentification par clé API.
Vérifie le header X-API-KEY sur toutes les routes /api/*.
Retourne 401 si la clé est absente ou incorrecte.
"""

import json
import os

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

# Routes accessibles sans authentification
PUBLIC_ROUTES = {"/health", "/docs", "/openapi.json", "/redoc", "/"}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Middleware vérifiant la clé API dans le header X-API-KEY."""

    def __init__(self, app):
        super().__init__(app)
        self.api_key = os.getenv("FASTAPI_SECRET_KEY", "")

    async def dispatch(self, request: Request, call_next):
        # Laisser passer les routes publiques et les assets Swagger
        path = request.url.path
        if path in PUBLIC_ROUTES or not path.startswith("/api"):
            return await call_next(request)

        key = request.headers.get("X-API-KEY") or request.headers.get("x-api-key")
        if not key or key != self.api_key:
            body = json.dumps({"detail": "Clé API invalide ou manquante. Fournissez le header X-API-KEY."})
            return Response(
                content=body,
                status_code=401,
                media_type="application/json",
                headers={"WWW-Authenticate": "X-API-KEY"},
            )

        return await call_next(request)
