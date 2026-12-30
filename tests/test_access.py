import base64
import hashlib
import json
import secrets

import pytest

from visionflow.access import Accounts


def test_queue_credentials_require_unique_provisioned_tokens():
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode()).hexdigest()
    for invalid in ({}, {"alice": token}, {"alice": digest, "bob": digest}):
        with pytest.raises(ValueError):
            Accounts(json.dumps(invalid))
    accounts = Accounts(json.dumps({"alice": digest}))

    def identify(value):
        return accounts.identify({"authorization": "Basic " + base64.b64encode(value).decode()})

    assert identify(("alice:" + token).encode()) == "alice"
    assert identify(("bob:" + token).encode()) is None
    assert identify(b"alice:invalid") is None
    assert identify(b"\xff") is None
