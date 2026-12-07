#!/usr/bin/env python3
"""Create or replace the local web login without storing a plaintext password."""
import getpass
import hashlib
import json
import os
from pathlib import Path

username = input('Username: ').strip()
password = getpass.getpass('Password: ')
confirmation = getpass.getpass('Confirm password: ')
if not username or not password or password != confirmation:
    raise SystemExit('Username/password missing or passwords do not match.')
salt = os.urandom(16)
data = {'username': username, 'salt': salt.hex(),
        'password_hash': hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1).hex()}
path = Path(__file__).resolve().parent.parent / '.auth.json'
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, 'w') as output:
    json.dump(data, output)
os.chmod(path, 0o600)
print(f'Local login saved to {path}.')
