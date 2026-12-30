"""Operator-issued queue credentials. Only digests of random tokens are configured."""

import base64
import hashlib
import json
import re
import secrets


class Accounts:
    def __init__(self, config: str):
        users = json.loads(config)
        if (
            not isinstance(users, dict)
            or not users
            or not all(
                re.fullmatch(r"[A-Za-z0-9._-]{1,64}", user)
                and isinstance(value, str)
                and re.fullmatch("[a-f0-9]{64}", value)
                for user, value in users.items()
            )
            or len(set(users.values())) != len(users)
        ):
            raise ValueError("Configure a unique queue token digest for each user.")
        self.users = users

    def identify(self, headers):
        scheme, _, encoded = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "basic":
            return None
        try:
            user, sep, token = (
                base64.b64decode(encoded, validate=True).decode("ascii").partition(":")
            )
        except ValueError:
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        if (
            secrets.compare_digest(self.users.get(user, "-" * 64), digest)
            and sep
            and len(token) >= 32
        ):
            return user
        return None


if __name__ == "__main__":
    token = secrets.token_urlsafe(32)
    print("Private token (give to one user):", token)
    print("Server digest:", hashlib.sha256(token.encode()).hexdigest())
