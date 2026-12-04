#!/usr/bin/env python3
"""Lokalni web interfejs za postojeći SKF RAG."""
import json
import os
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
APP = Path(os.environ.get('SKF_RAG_APP', str(ROOT.parent))).resolve()
LOCK = threading.Lock()
# Treat model output as untrusted text; raw HTML and images are disabled.
MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table").disable("image")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, content_type):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code, data):
        if isinstance(data.get('answer'), str):
            data['answer_html'] = MARKDOWN.render(data['answer'])
        self.send(code, json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self):
        paths = {'/': ('index.html', 'text/html; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8')}
        item = paths.get(urlsplit(self.path).path)
        if not item:
            self.send(404, b'Not found', 'text/plain'); return
        self.send(200, (ROOT / item[0]).read_bytes(), item[1])

    def do_POST(self):
        if self.path != '/api/chat':
            self.reply(404, {'error': 'Unknown endpoint.'}); return
        host = self.headers.get('Host', '')
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        if host not in allowed or (origin and origin not in {f'http://{h}' for h in allowed}):
            self.reply(403, {'error': 'Request not allowed.'}); return
        if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
            self.reply(415, {'error': 'Invalid request format.'}); return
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
    port = int(os.environ.get('SKF_CHAT_PORT', '8766'))
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'SKF chat: http://127.0.0.1:{port}', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
