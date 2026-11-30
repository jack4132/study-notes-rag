"""
auth.py
-------
Firebase Auth token verification for FastAPI.

Frontends (Web + Android) sign the user in via Firebase Auth (Google or
Email/Password), then send the user's Firebase ID token on every API call:

    Authorization: Bearer <id_token>

This module verifies that token server-side and extracts a stable
`uid` - this is the ONLY thing we trust to tag/filter documents by owner.
We never trust a client-supplied user id directly (that would let anyone
impersonate anyone else just by sending a different string).

Setup required (one-time):
  1. Firebase Console -> Project settings -> Service accounts ->
     "Generate new private key" -> downloads a JSON file.
  2. Set FIREBASE_SERVICE_ACCOUNT_PATH in .env to point at that file
     (keep it OUT of git - it's a secret).
"""

import os
import firebase_admin
from firebase_admin import credentials, auth as firebase_auth
from fastapi import Header, HTTPException

_SERVICE_ACCOUNT_PATH = os.environ.get("FIREBASE_SERVICE_ACCOUNT_PATH")

if not _SERVICE_ACCOUNT_PATH:
    raise RuntimeError(
        "FIREBASE_SERVICE_ACCOUNT_PATH is not set in .env - auth cannot "
        "start without it. See auth.py docstring for setup steps."
    )

_cred = credentials.Certificate(_SERVICE_ACCOUNT_PATH)
firebase_admin.initialize_app(_cred)


async def get_current_user(authorization: str = Header(default=None)) -> str:
    """
    FastAPI dependency: reads the `Authorization: Bearer <token>` header,
    verifies it against Firebase, and returns the verified `uid`.
    Raises 401 if missing/invalid/expired - use as a route dependency:

        @app.post("/api/upload")
        async def upload(..., uid: str = Depends(get_current_user)):
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    id_token = authorization.removeprefix("Bearer ").strip()
    try:
        decoded = firebase_auth.verify_id_token(id_token)
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    return decoded["uid"]
