"""Health signals only from the owned worker, never parsed from client data."""
from collections import deque
import ctypes
from datetime import datetime
import http.client
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import threading
import time
import psutil

class Perf(ctypes.Structure):
    _fields_ = [('size',ctypes.c_uint32)] + [(k,ctypes.c_size_t) for k in
        'commit limit peak physical available cache kernel paged nonpaged page'.split()] + [
        (k,ctypes.c_uint32) for k in ('handles','processes','threads')]

def memory():
    mem=psutil.virtual_memory()
    out=dict(ram_free_mib=mem.available>>20)
    if os.name=='nt':
        p=Perf()
        p.size=ctypes.sizeof(p)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p),p.size):
            out.update(commit_free_mib=(p.limit-p.commit)*p.page>>20,commit_limit_mib=p.limit*p.page>>20)
    return out

def snapshot(port):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=.6)
    try:
        c.request('GET','/metrics')
        resp=c.getresponse()
        if resp.status!=200:return {}
        obj=json.loads(resp.read(262144))
        data={k:obj[k] for k in ('current_pos','active_expert_slots','kv_spill_pages','host_pages','nvme_pages')
                if type(obj.get(k)) is int}
        for group, prefix, fields in (
            ("kv_io","kv_","read_bytes read_us wait_us d2h_bytes hits misses evictions stage_calls mask_calls "
             "prefetch_reads prefetch_hits promotions promotion_us deferred pressure_spills limit_spills "
             "stage_slots pool_pages mapped_bytes vram_pages"),
            ("speculative","spec_","rounds drafted accepted"),
            ("expert_cache","expert_","decode_hits decode_misses")):
            src=obj.get(group)
            if isinstance(src,dict):
                data.update({prefix+k:src[k] for k in fields.split() if type(src.get(k)) is int})
        return data
    except (OSError,ValueError,http.client.HTTPException):
        return {}
    finally:
        c.close()

class Guard:
    pattern=re.compile(r'\[pulse-fault\] (oom|d2h_oom|reset_oom|reset_failed|fatal|generation_error)'+r' (\d{1,10})'*6)
    def __init__(self,folder,model):
        self.folder=folder
        self.model=model
        self.pending=threading.Event()
        self.reason=''
        self.attempts=deque()
        self.restarts=0
        self.stats={}
        self.pid=0
        self.log=None
        self.mutex=threading.Lock()
        self.last=0
        self.last_fault=0
        self.sampled_at=0
        self.last_worker=None

    def event(self,kind,**fields):
        # Only internal enums and whitelisted numerical counters are recorded.
        try:
            row=dict(at=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                     model=self.model,host=os.getpid(),worker=self.pid,event=kind,**memory())
            row.update(self.stats)
            if self.stats:row["sample_age_ms"]=int(1000*(time.monotonic()-self.sampled_at))
            row.update(fields)
            row['disk_free_mib']=psutil.disk_usage(str(self.folder)).free>>20
            with self.mutex:
                if self.log is None:
                    self.log=RotatingFileHandler(self.folder/'extensa-health.jsonl',encoding='utf8',
                                                maxBytes=2*1024*1024,backupCount=3)
                self.log.handle(logging.LogRecord('health',logging.INFO,'',0,
                    json.dumps(row,separators=(',',':')),(),None))
        except (OSError,ValueError,TypeError):
            pass

    def sample(self,hardware,port,active,live):
        values=snapshot(port)
        values.update({k:live[k] for k in ('phase','generated','prompt_tokens','reasoning_tokens','reused')
                       if k in live})
        for key in ('gpu_mem_used','gpu_mem_total'):
            if key in hardware:values[key+'_mib']=int(hardware[key]/1048576)
        if 'gpu_mem_total' in hardware:
            values['gpu_free_mib']=int((hardware['gpu_mem_total']-hardware['gpu_mem_used'])/1048576)
        now=time.monotonic()
        dt=now-self.sampled_at
        if self.last_worker==self.pid and 0<dt<10:
            def delta(key):
                if key in values and key in self.stats and values[key]>=self.stats[key]:
                    return values[key]-self.stats[key]
            for src,dest,scale in (("kv_read_bytes","kv_read_mib_s",1048576),
                                   ("kv_wait_us","kv_wait_ms_s",1000),
                                   ("kv_read_us","kv_read_ms_s",1000)):
                diff=delta(src)
                if diff is not None:
                    values[dest]=round(diff/scale/dt,2)
            for a,b,out in (("kv_hits","kv_misses","kv_hit_pct"),
                            ("expert_decode_hits","expert_decode_misses","expert_hit_pct"),
                            ("spec_accepted","spec_drafted","spec_accept_pct")):
                x,y=delta(a),delta(b)
                if x is None or y is None:continue
                denom=y if a=="spec_accepted" else x+y
                if denom:values[out]=round(100*x/denom,1)
        self.last_worker=self.pid
        self.sampled_at=now
        self.stats=values
        now=time.monotonic()
        if active or now-self.last_fault<60 or now-self.last>=60:
            self.last=now
            self.event('sample')

    def signal(self,line):
        m=self.pattern.fullmatch(line.rstrip('\r\n'))
        if not m:return False
        fields=dict(zip(('prompt_tokens','generated','active_expert_slots','kv_spill_pages',
                         'host_pages','nvme_pages'),map(int,m.groups()[1:])))
        self.fault(m[1],**fields)
        return True

    def fault(self,kind,**fields):
        self.last_fault=time.monotonic()
        if kind!='generation_error' and not self.pending.is_set():
            self.reason=kind
            self.pending.set()
        self.event(kind,**fields)

    def allow_restart(self):
        now=time.monotonic()
        while self.attempts and now-self.attempts[0]>=600:self.attempts.popleft()
        if len(self.attempts)>=2:return False
        self.attempts.append(now)
        return True
