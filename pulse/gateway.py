"""Single-flight loopback gateway adapted from Pulse. One owned worker only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
from pathlib import Path
import select
import socket
import threading
import time

from launcher import CONTEXT, HOST, MODEL, LIMIT
from extensa_guard import memory
from webp_input import MAX_BODY, WebPError, normalize_webp

operation = threading.Lock()
lock = threading.Lock()
closing = threading.Event()
active = 0
since = 0.0
progress = {}
cancellations = dict(before_dispatch=0, forwarded=0)
ROUTES = {"/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens"}
PHASES = {"reading", "waiting", "transition", "thinking", "answer", "tool", "done"}
FIELDS = ("prompt_tokens","prompt_total","prompt_read","reused","generated","reasoning_tokens",
          "tok_s","tok_s_mean","prefill_tok_s_mean","first_engine_token_s","first_text_s","rollback_tokens")

def live(ev):
    with lock:
        progress.clear()
        if isinstance(ev, dict) and ev.get("phase") in PHASES:
            progress.update(phase=ev["phase"])
            progress.update({k:ev[k] for k in FIELDS if type(ev.get(k)) in (int,float) and 0<=ev[k]<1e12})


class Server(ThreadingHTTPServer):
    daemon_threads = False
    allow_reuse_address = False

    def __init__(self, port, guard, metrics):
        super().__init__((HOST, port), Handler, bind_and_activate=False)
        self.guard = guard
        self.metrics = metrics
        self.worker = None
        self.timeout = .4
        self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        try:
            self.server_bind()
        except OSError:
            self.server_close()
            raise


def prepare(path, obj):
    if not isinstance(obj, dict):
        raise ValueError
    obj["model"] = MODEL
    if path.endswith("/count_tokens"):
        return obj
    key = "max_output_tokens" if path == "/v1/responses" else "max_tokens"
    keys = ("max_completion_tokens", "max_tokens", "max_output_tokens")
    values = [obj.pop(k) for k in keys if k in obj and obj[k] is not None]
    if any(type(n) is not int or n < 1 for n in values):
        raise ValueError
    obj[key] = min([LIMIT]+values)
    # DSH uses the chat-template convention. Extensa reads the top-level field.
    if path=="/v1/chat/completions":
        template=obj.get("chat_template_kwargs") or {}
        reasoning=obj.get("reasoning") or {}
        if not isinstance(template,dict):raise ValueError
        effort=obj.get("reasoning_effort")
        if effort in (None,"") and isinstance(reasoning,dict):effort=reasoning.get("effort")
        if template.get("enable_thinking") is False or effort is False:
            effort="off"
        elif template.get("reasoning_effort") is not None:
            effort=template["reasoning_effort"]
        if effort not in (None,""):
            levels={"none":"off","off":"off","disabled":"off","minimal":"off","false":"off",
                    "low":"low","medium":"high","high":"high","xhigh":"xhigh","max":"xhigh","maximum":"xhigh"}
            normalized=levels.get(str(effort).lower())
            if not normalized:raise ValueError
            obj["reasoning_effort"]=normalized
    off=obj.get("reasoning_effort")=="off"
    for k,v in (("temperature",.7 if off else 1.0), ("top_p",.8 if off else .95), ("top_k",20)):
        if obj.get(k) is None:
            obj[k] = v
    return obj

def disconnected(client):
    # Only probe after consuming the entire POST body. Never consume later bytes.
    try:
        readable, _, errors = select.select([client], [], [client], 0)
        return bool(errors or (readable and not client.recv(1, socket.MSG_PEEK)))
    except (BlockingIOError, InterruptedError):
        return False
    except (OSError, ValueError):
        return True


def drop_disconnected(client):
    if not disconnected(client):
        return False
    with lock:
        cancellations["before_dispatch"] += 1
    return True


def watch_client(client, upstream, finished, cancelled):
    # Extensa checks its own socket between prefill batches. getresponse() and
    # read1() can both block until the first token, hiding the original FIN.
    while not finished.is_set():
        if disconnected(client):
            if finished.is_set():
                return
            cancelled.set()
            with lock:
                cancellations["forwarded"] += 1
            try:
                upstream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return
        finished.wait(.05)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def reply(self,code,obj):
        data=json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        hosts = (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
        return self.headers.get("Host") in hosts and self.headers.get("Origin") in (
            None, *("http://"+h for h in hosts))

    def do_GET(self):
        if not self.allowed():
            return self.reply(403,{})
        if self.path == "/":
            data = Path(__file__).with_name("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Security-Policy","default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        ready = not closing.is_set() and not self.server.guard.pending.is_set()
        if self.path in ("/health","/v1/status"):
            return self.reply(200 if ready else 503,dict(service="qwen4-8gb", model=MODEL,
                  loaded=ready, in_flight=active, max_context=CONTEXT, max_output_tokens=LIMIT))
        if self.path == "/metrics":
            with lock:
                snap = dict(live=dict(progress), in_flight=active, cancellations=dict(cancellations))
            return self.reply(200,dict(**snap, recovering=self.server.guard.pending.is_set(),
                                       **self.server.metrics.snapshot()))
        if self.path == "/v1/models":
            return self.reply(200,dict(object="list",data=[dict(id=MODEL,object="model",
                owned_by="extensa",max_model_len=CONTEXT,max_output_tokens=LIMIT)]))
        self.reply(404,{})

    def do_POST(self):
        global active,since
        guard = self.server.guard
        if not self.allowed():return self.reply(403,{})
        if self.path not in ROUTES:return self.reply(404,{})
        with lock:
            if closing.is_set() or guard.pending.is_set():return self.reply(503,{})
            if not active:since=time.monotonic()
            active+=1
        conn=None
        sent=False
        finished=threading.Event()
        cancelled=threading.Event()
        watcher=res=None
        operation.acquire()
        with lock:
            since=time.monotonic()
            progress.clear()
        try:
            if closing.is_set() or guard.pending.is_set():return self.reply(503,{"error":{"message":"Extensa stopped"}})
            conn=http.client.HTTPConnection(HOST,self.server.worker.port,timeout=3600)
            self.connection.settimeout(60)
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=64*1024*1024 or self.headers.get("Transfer-Encoding"):raise ValueError
            raw=self.rfile.read(n)
            if drop_disconnected(self.connection):return
            if len(raw)!=n:raise ValueError
            req=json.loads(raw)
            del raw
            if not isinstance(req,dict):raise ValueError
            converted=normalize_webp(req)
            req=prepare(self.path,req)
            body=json.dumps(req,ensure_ascii=False,separators=(",",":")).encode()
            if converted and len(body)>MAX_BODY:
                return self.reply(413,{"error":{"type":"request_too_large","message":"Request exceeds 32 MiB after WebP conversion. Reduce the image size."}})
            if drop_disconnected(self.connection):return
            if not self.path.endswith("/count_tokens"):
                mem=memory()
                if mem['ram_free_mib']<512 or mem.get('commit_free_mib',2048)<1024:
                    guard.event("low_memory_rejected")
                    return self.reply(503,{"error":{"message":"Low system memory or commit headroom. Free memory before retrying."}})
            if drop_disconnected(self.connection):return
            conn.connect()
            # Keep the socket reference even when HTTPConnection detaches it
            # for a Connection: close response. Stop this watcher before unlock.
            watcher=threading.Thread(target=watch_client,
                args=(self.connection,conn.sock,finished,cancelled),daemon=True)
            watcher.start()
            conn.request("POST",self.path,body,{"Content-Type":"application/json"})
            del body
            res=conn.getresponse()
            if cancelled.is_set():return
            sent=True
            self.send_response(res.status)
            self.send_header("Content-Type",res.getheader("Content-Type","application/json"))
            self.send_header("Cache-Control","no-store")
            self.send_header("Connection","close")
            self.end_headers()
            while block:=res.read1(65536):
                self.wfile.write(block)
            finished.set()
            if cancelled.is_set():return
        except WebPError as exc:
            if not sent:self.reply(400,{"error":{"type":"invalid_request_error","message":str(exc)}})
        except (ValueError,RecursionError):
            if not sent:self.reply(400,{"error":{"message":"Invalid request or output limit"}})
        except (OSError,http.client.HTTPException):
            if not sent and not cancelled.is_set() and not disconnected(self.connection):
                self.reply(502,{"error":{"message":"Extensa unavailable"}})
        finally:
            try:
                finished.set()
                if watcher and watcher.ident is not None:watcher.join()
                if res is not None:res.close()
                if conn is not None:conn.close()
            finally:
                with lock:
                    active-=1
                    progress.clear()
                operation.release()
