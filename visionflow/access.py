"""Operator-issued queue credentials. Only digests of random tokens are configured."""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets


class Accounts:
    def __init__(self, config: str, db=None):
        self.db = db
        users = json.loads(config)
        if (
            not isinstance(users, dict)
            or (not users and db is None)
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

    def credential(self, user):
        if self.db is not None:
            managed = self.db.hget("vf:accounts", user)
            if managed is not None:
                return managed
        return self.users.get(user)

    def login(self, headers):
        """Bind a session to the exact credential that authenticated it."""
        pair = self.basic(headers)
        if not pair:
            return None
        token = secrets.token_urlsafe(32)
        self.db.setex(session_key(token), SESSION_SECONDS, json.dumps(pair))
        return token

    def identify(self, headers, cookie=None):
        auth = headers.get("authorization", "")
        if auth and not auth.lower().startswith("bearer "):
            pair = self.basic(headers)
            return pair[0] if pair else None
        token = auth[7:] if auth else cookie
        if token and self.db is not None:
            value = self.db.get(session_key(token))
            if value:
                user, version = json.loads(value)
                if self.credential(user) == version:
                    return user
        return None

    def basic(self, headers):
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
            secrets.compare_digest(self.credential(user) or "-" * 64, digest)
            and sep
            and len(token) >= 32
        ):
            return user, digest
        return None


SESSION_SECONDS = 8 * 3600
COOKIE = "__Host-vf_session"


def session_key(token):
    return "vf:session:" + hashlib.sha256(token.encode()).hexdigest()


def manage(db, action, user):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", user):
        raise ValueError("Invalid username")
    token = secrets.token_urlsafe(32) if action == "issue" else None
    # A tombstone prevents falling back to an older bootstrap credential.
    db.hset(
        "vf:accounts", user, hashlib.sha256(token.encode()).hexdigest() if token else "disabled"
    )
    return token


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("issue", "revoke", "generate"), nargs="?", default="generate"
    )
    parser.add_argument("user", nargs="?")
    args = parser.parse_args()
    if args.action == "generate":
        token = secrets.token_urlsafe(32)
        print("Private token (give to one user):", token)
        print("Server digest:", hashlib.sha256(token.encode()).hexdigest())
    else:
        from redis import Redis

        if not args.user:
            parser.error("Specify a username")
        db = Redis.from_url(os.environ["VISIONFLOW_REDIS_URL"], decode_responses=True)
        if token := manage(db, args.action, args.user):
            print("Private token (give to one user):", token)
