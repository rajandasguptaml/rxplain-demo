"""Optional local accounts for the app.

An account holds a username, a display name, a role, a specialty, an optional workplace and display
preferences. Passwords are stored only as scrypt hashes with a random salt. Nothing a user types into the
app's main form (patient details such as diagnoses, procedures and drugs, or question text) and no API key is
ever written here.

The accounts file lives outside the repository (default: ~/.<app>/accounts.json; override with
ACCOUNTS_PATH). Sign-in sessions use a random token; only its SHA-256 hash is stored, with an expiry.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

ROLES = ["Doctor", "Nurse", "Pharmacist", "Medical student", "Researcher", "Other"]
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
MIN_PASSWORD = 8
SESSION_DAYS = 7
MAX_FAILURES, LOCK_SECONDS = 5, 300
PROFILE_FIELDS = ("name", "role", "specialty", "workplace", "prefs")
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}


class AccountError(ValueError):
    """A message that is safe to show to the user."""


def _hash_password(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT).hex()


def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def public(user):
    """The part of an account record that the page may show."""
    return {k: user.get(k) for k in ("username", *PROFILE_FIELDS, "created")}


class Accounts:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._failures = {}  # username -> (count, first failure time); kept in memory only

    # ------------------------------------------------------------------ storage
    def _load(self):
        if not self.path.exists():
            return {"users": {}, "sessions": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ accounts
    @staticmethod
    def clean_username(username):
        return (username or "").strip().lower()

    def create(self, username, password, name="", role="Doctor", specialty="", workplace=""):
        username = self.clean_username(username)
        if not USERNAME_RE.match(username):
            raise AccountError("Choose a username of 3 to 32 characters: lowercase letters, digits, dot, dash or "
                               "underscore, starting with a letter or digit.")
        self._check_password(password, username)
        if role not in ROLES:
            raise AccountError("Choose a role from the list.")
        with self._lock:
            data = self._load()
            if username in data["users"]:
                raise AccountError("That username is taken. Try another one, or sign in.")
            salt = secrets.token_bytes(16)
            data["users"][username] = {
                "username": username, "salt": salt.hex(), "hash": _hash_password(password, salt),
                "name": name.strip()[:80], "role": role, "specialty": specialty.strip()[:80],
                "workplace": workplace.strip()[:120], "prefs": {}, "created": time.strftime("%Y-%m-%d")}
            self._save(data)
            return public(data["users"][username])

    @staticmethod
    def _check_password(password, username):
        if len(password or "") < MIN_PASSWORD:
            raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
        if password.strip().lower() == username:
            raise AccountError("The password must differ from the username.")

    def locked_for(self, username):
        count, first = self._failures.get(self.clean_username(username), (0, 0.0))
        left = LOCK_SECONDS - (time.time() - first)
        return int(left) if count >= MAX_FAILURES and left > 0 else 0

    def verify(self, username, password):
        """Return the public profile, or None. Raises AccountError while the username is locked."""
        username = self.clean_username(username)
        wait = self.locked_for(username)
        if wait:
            raise AccountError(f"Too many attempts. Try again in {wait // 60 + 1} minutes.")
        user = self._load()["users"].get(username)
        # hash even for an unknown name, so the response time does not reveal which usernames exist
        salt = bytes.fromhex(user["salt"]) if user else b"\0" * 16
        ok = hmac.compare_digest(_hash_password(password or "", salt), user["hash"] if user else "0" * 64)
        if user and ok:
            self._failures.pop(username, None)
            return public(user)
        count, first = self._failures.get(username, (0, time.time()))
        if time.time() - first > LOCK_SECONDS:
            count, first = 0, time.time()
        self._failures[username] = (count + 1, first)
        return None

    def get(self, username):
        user = self._load()["users"].get(self.clean_username(username))
        return public(user) if user else None

    def update(self, username, **fields):
        with self._lock:
            data = self._load()
            user = data["users"][self.clean_username(username)]
            for k, v in fields.items():
                if k not in PROFILE_FIELDS:
                    raise KeyError(k)
                if k == "role" and v not in ROLES:
                    raise AccountError("Choose a role from the list.")
                user[k] = v.strip()[:120] if isinstance(v, str) else v
            self._save(data)
            return public(user)

    def change_password(self, username, old, new):
        username = self.clean_username(username)
        if not self.verify(username, old):
            raise AccountError("The current password is not right.")
        self._check_password(new, username)
        with self._lock:
            data = self._load()
            salt = secrets.token_bytes(16)
            data["users"][username].update(salt=salt.hex(), hash=_hash_password(new, salt))
            data["sessions"] = {h: s for h, s in data["sessions"].items() if s["user"] != username}
            self._save(data)

    def delete(self, username):
        username = self.clean_username(username)
        with self._lock:
            data = self._load()
            data["users"].pop(username, None)
            data["sessions"] = {h: s for h, s in data["sessions"].items() if s["user"] != username}
            self._save(data)

    # ------------------------------------------------------------------ sessions
    def new_session(self, username):
        token = secrets.token_urlsafe(32)
        with self._lock:
            data = self._load()
            now = time.time()
            data["sessions"] = {h: s for h, s in data["sessions"].items() if s["expires"] > now}
            data["sessions"][_token_hash(token)] = {"user": self.clean_username(username),
                                                    "expires": now + SESSION_DAYS * 86400}
            self._save(data)
        return token

    def from_session(self, token):
        if not isinstance(token, str) or not token:
            return None
        data = self._load()
        s = data["sessions"].get(_token_hash(token))
        if not s or s["expires"] < time.time():
            return None
        user = data["users"].get(s["user"])
        return public(user) if user else None

    def end_session(self, token):
        if not isinstance(token, str) or not token:
            return
        with self._lock:
            data = self._load()
            data["sessions"].pop(_token_hash(token), None)
            self._save(data)
