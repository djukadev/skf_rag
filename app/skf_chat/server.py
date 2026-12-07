#!/usr/bin/env python3
"""Lokalni web interfejs za postojeći SKF RAG."""
import json
import hashlib
import hmac
import secrets
import time
import re
from http.cookies import SimpleCookie, CookieError
import os
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
APP = Path(os.environ.get('SKF_RAG_APP', str(ROOT.parent))).resolve()
LOCK = threading.Lock()
SESSION_LOCK = threading.Lock()
SESSIONS = {}
SESSION_TTL = 8 * 60 * 60
AUTH_FILE = APP / ".auth.json"
# Treat model output as untrusted text; raw HTML and images are disabled.
MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table").disable("image")


def get_port():
    """Environment overrides app/.env; never execute the .env as code."""
    value = os.environ.get('SKF_CHAT_PORT')
    env_path = APP / '.env'
    if value is None and env_path.is_file():
        for line in env_path.read_text(encoding='utf-8').splitlines():
            name, sep, candidate = line.strip().partition('=')
            if sep and name.strip() == 'SKF_CHAT_PORT':
                value = candidate.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                break
    if value is None:
        return 8766
    try:
        port = int(value)
    except ValueError:
        raise ValueError('SKF_CHAT_PORT must be an integer between 1 and 65535') from None
    if not 1 <= port <= 65535:
        raise ValueError('SKF_CHAT_PORT must be an integer between 1 and 65535')
    return port


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, content_type, headers=None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code, data):
        if isinstance(data.get('answer'), str):
            data['answer_html'] = MARKDOWN.render(data['answer'])
        self.send(code, json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def session_token(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get('Cookie', ''))
            token = cookie['skf_session'].value if 'skf_session' in cookie else ''
        except CookieError:
            return ''
        with SESSION_LOCK:
            expiry = SESSIONS.get(token, 0)
            if expiry <= time.time():
                SESSIONS.pop(token, None)
                return ''
        return token

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/login.css':
            self.send(200, (ROOT / 'login.css').read_bytes(), 'text/css; charset=utf-8'); return
        if path == '/login.js':
            self.send(200, (ROOT / 'login.js').read_bytes(), 'text/javascript; charset=utf-8'); return
        if not self.session_token():
            if path in ('/', '/login'):
                self.send(200, (ROOT / 'login.html').read_bytes(), 'text/html; charset=utf-8'); return
            self.send(401, b'Authentication required', 'text/plain'); return
        if path == '/login':
            self.send(303, b'', 'text/plain', {'Location': '/'}); return
        if path == '/api/document':
            self.serve_document(); return
        paths = {'/': ('index.html', 'text/html; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8')}
        item = paths.get(urlsplit(self.path).path)
        if not item:
            self.send(404, b'Not found', 'text/plain'); return
        self.send(200, (ROOT / item[0]).read_bytes(), item[1])

    def serve_document(self):
        """Serve only a named PDF directly in the local document directory."""
        values = parse_qs(urlsplit(self.path).query).get('file', [])
        if len(values) != 1 or Path(values[0]).name != values[0] or not values[0].lower().endswith('.pdf'):
            self.send(404, b'Document not found', 'text/plain'); return
        directory = (APP / 'dokumenti').resolve()
        path = directory / values[0]
        if path.is_symlink() or not path.is_file() or path.resolve().parent != directory:
            self.send(404, b'Document not found', 'text/plain'); return
        try:
            with path.open('rb') as pdf:
                size = os.fstat(pdf.fileno()).st_size
                start, end = 0, size - 1
                header = self.headers.get('Range')
                if header:
                    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header.strip())
                    if not match or not (match.group(1) or match.group(2)) or size == 0:
                        self.send(416, b'', 'text/plain', {'Content-Range': f'bytes */{size}'}); return
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), end) if last else end
                    else:
                        length = int(last)
                        start = max(0, size - length) if length else size
                    if start >= size or start > end:
                        self.send(416, b'', 'text/plain', {'Content-Range': f'bytes */{size}'}); return
                self.send_response(206 if header else 200)
                self.send_header('Content-Type', 'application/pdf')
                self.send_header('Content-Disposition', 'inline')
                self.send_header('Content-Length', str(max(0, end - start + 1)))
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Cache-Control', 'private, no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                if header:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.end_headers()
                pdf.seek(start)
                remaining = max(0, end - start + 1)
                while remaining:
                    chunk = pdf.read(min(65536, remaining))
                    if not chunk: break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (OSError, BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self):
        if self.path not in ('/api/chat', '/api/login', '/api/logout'):
            self.reply(404, {'error': 'Unknown endpoint.'}); return
        host = self.headers.get('Host', '')
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        if host not in allowed or (origin and origin not in {f'http://{h}' for h in allowed}):
            self.reply(403, {'error': 'Request not allowed.'}); return
        if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
            self.reply(415, {'error': 'Invalid request format.'}); return
        if self.path == '/api/logout':
            token = self.session_token()
            with SESSION_LOCK:
                SESSIONS.pop(token, None)
            self.send(200, b'{}', 'application/json', {'Set-Cookie': 'skf_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0'}); return
        if self.path == '/api/chat' and not self.session_token():
            self.reply(401, {'error': 'Please sign in.'}); return
        if self.path == '/api/login':
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n <= 4096: raise ValueError()
                data = json.loads(self.rfile.read(n))
                username, password = data.get('username'), data.get('password')
                if not isinstance(username, str) or not isinstance(password, str) or len(password) > 1024: raise ValueError()
                auth = json.loads(AUTH_FILE.read_text(encoding='utf-8'))
                hashed = hashlib.scrypt(password.encode(), salt=bytes.fromhex(auth['salt']), n=16384, r=8, p=1).hex()
                valid = hmac.compare_digest(username, auth['username']) & hmac.compare_digest(hashed, auth['password_hash'])
            except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError):
                self.reply(401, {'error': 'Invalid username or password.'}); return
            if not valid:
                self.reply(401, {'error': 'Invalid username or password.'}); return
            token = secrets.token_urlsafe(32)
            with SESSION_LOCK:
                now = time.time()
                for old in [key for key, expiry in SESSIONS.items() if expiry <= now]: SESSIONS.pop(old, None)
                SESSIONS[token] = now + SESSION_TTL
            self.send(200, b'{}', 'application/json', {'Set-Cookie': f'skf_session={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_TTL}'}); return
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 16384: raise ValueError()
            data = json.loads(self.rfile.read(n))
            question = data.get('question')
            provider = data.get('provider', 'deepseek')
            if provider not in ('ollama', 'deepseek'): raise ValueError()
            if not isinstance(question, str) or not question.strip() or len(question) > 4000 or chr(0) in question: raise ValueError()
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError, AttributeError):
            self.reply(400, {'error': 'Enter a question of up to 4,000 characters.'}); return
        if not LOCK.acquire(blocking=False):
            self.reply(429, {'error': 'Another request is in progress. Please try again when it finishes.'}); return
        try:
            try:
                result = subprocess.run([str(APP / '.venv/bin/python'), str(APP / 'rag_v3.py'), '--table-db', str(APP / 'skf_clearance_pilot.sqlite'), '--provider', provider, '--question', question.strip()], cwd=str(APP), text=True, capture_output=True, timeout=1200, env={**os.environ, 'PYTHONDONTWRITEBYTECODE':'1'})
            except subprocess.TimeoutExpired:
                self.reply(504, {'error': 'The request timed out after 20 minutes.'}); return
            except OSError:
                self.reply(503, {'error': 'The RAG program is unavailable. Check the installation.'}); return
            output = result.stdout.strip()
            if result.returncode != 0 and not output.startswith('Numeričko pitanje'):
                error = result.stderr.strip()
                if 'Nema tačno jednog rezultata' in error:
                    self.reply(400, {'error': 'No unique table result was found. The supported range is 18 < d ≤ 200 mm.'})
                elif 'Tabelarni odgovor nije dostupan' in error:
                    self.reply(503, {'error': 'The table lookup is unavailable. Check the database and run its structural validation.'})
                elif 'DEEPSEEK_API_KEY is missing' in error:
                    self.reply(503, {'error': 'DeepSeek API key is missing from the app environment.'})
                elif 'DeepSeek API returned HTTP' in error:
                    self.reply(503, {'error': 'DeepSeek rejected the request. Check the API key, account balance, and model access.'})
                elif 'Could not connect to the DeepSeek API' in error:
                    self.reply(503, {'error': 'Could not connect to the DeepSeek API.'})
                else:
                    self.reply(503, {'error': 'The RAG could not process the question. Check that the required services are running.'})
                return
            if '\nANSWER\n' in output:
                answer_part = output.split('\nANSWER\n', 1)[1].lstrip('=\n')
                answer_part, _, rest = answer_part.partition('\nSOURCES PROVIDED TO MODEL:')
                lines = answer_part.strip().splitlines()
                warnings = [x for x in lines if x.startswith('[WARNING]')]
                answer = '\n'.join(x for x in lines if not x.startswith('[WARNING]')).strip()
                sources = [line.strip() for line in rest.splitlines() if line.strip().startswith('[S')]
                self.reply(200, {'kind':'rag','answer':answer,'warnings':warnings,'sources':sources,'ok':result.returncode==0})
            else:
                if output.startswith('Porodica:'):
                    translations = [
                        ('Porodica:', 'Family:'), ('prečnik otvora:', 'bore diameter:'),
                        ('klasa:', 'class:'), ('Radijalni unutrašnji zazor:', 'Radial internal clearance:'),
                        ('Izvor:', 'Source:'), ('PDF strana', 'PDF page'),
                        ('Strukturna provera je prošla. Poređenje sa PDF-om izvršio je AI vizuelnim prepisom; nije nezavisna ljudska provera. Pre inženjerske primene proverite originalnu tabelu i primenljivost na ležaj.', 'The structural validation passed. An AI visually transcribed and compared the PDF values; this is not an independent human review. Before engineering use, check the original table and its applicability to the bearing.')
                    ]
                    for old, new in translations: output = output.replace(old, new)
                    self.reply(200, {'kind':'table', 'answer':output, 'warnings':[], 'sources':[], 'ok':True})
                elif output.startswith('Numeričko pitanje'):
                    self.reply(200, {'kind':'notice', 'answer':'Please include the bearing family, one bore diameter in mm, and one clearance class in the same question. For example: What is the C3 clearance for a deep groove ball bearing with a 30 mm bore? For comparisons, ask separate questions.', 'warnings':[], 'sources':[], 'ok':False})
                else:
                    self.reply(200, {'kind':'notice', 'answer':output or result.stderr.strip(), 'warnings':[], 'sources':[], 'ok':result.returncode==0})
        finally:
            LOCK.release()

if __name__ == '__main__':
    port = get_port()
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'SKF chat: http://127.0.0.1:{port}', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
