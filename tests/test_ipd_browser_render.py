"""Optional real WebGL smoke test (Chromium/Playwright, software rendering)."""
import json,threading,time,urllib.parse,shutil
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'web'
def payload(seed):
    rng=np.random.default_rng(seed);n=900
    a=np.zeros((n,32),np.uint8);f=a.view('<f4').reshape(n,8)
    f[:,:2]=rng.uniform(-.8,.8,(n,2));f[:,2]=rng.uniform(1.5,3.5,n)
    f[:,3:6]=rng.uniform(.012,.075,(n,3));a[:,24:27]=rng.integers(15,240,(n,3));a[:,27]=rng.integers(80,245,n);a[:,28:32]=[255,128,128,128]
    return b'SVRPACK1'+a.tobytes()
jobs=[];results={};lock=threading.Lock();payloads={str(i):payload(i) for i in range(2)}
for center in (False,True):
    for mode in ('legacy','persistent','prepared','single','legacy'):
        for i in range(2):
            name=f'{int(center)}-{mode}-{i}-{len(jobs)}';job=dict(id=name,url='/payload/'+str(i),filename='frame.ply',extrinsics=np.eye(4).tolist(),intrinsics=[[210,0,160],[0,210,96],[0,0,1]],timeout=12,stereo=dict(mode='fixed',projection='Parallel off-axis',baseline_m=.064,convergence_m=3,intensity=30,depth_scale=1,splat_scale=1),browser_fast=True,packed=True,parallel_workers=1,rgba_size=[640,192+48*center])
            if mode!='legacy':job['render_experiment']=mode
            if center:job['center_size']=[80,48]
            jobs.append(job)
# Ordinary binary PLY from the same schema as SHARP's fallback exporter.
# Derive equivalent attributes from packed synthetic geometry for exact comparison.
for i in range(2):
    packed=np.frombuffer(payloads[str(i)][8:],np.uint8).reshape(-1,32)
    f=packed.view('<f4').reshape(-1,8);a=np.zeros((len(f),14),dtype='<f4')
    a[:,:3]=f[:,:3];a[:,3:6]=(packed[:,24:27]/255.-.5)/.28209479177387814
    alpha=packed[:,27]/255.;a[:,6]=np.log(alpha/(1-alpha));a[:,7:10]=np.log(f[:,3:6]);a[:,10]=1
    names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\n'+''.join('property float '+n+'\n' for n in names)+'end_header\n'
    payloads['ply'+str(i)]=header.encode('ascii')+a.tobytes()
for center in (False,True):
    for i in range(2):
        original=next(j for j in jobs if j['url']=='/payload/'+str(i) and bool(j.get('center_size'))==center and 'render_experiment' not in j)
        for repeat in range(2):
            jobs.append(dict(original,id=f'ply-{int(center)}-{i}-{repeat}',url='/payload/ply'+str(i),packed=False))
all_jobs=list(jobs)
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(ROOT),**kw)
    def log_message(self,*a):pass
    def respond(self,data,typ='application/json'):
        self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        path=urllib.parse.urlsplit(self.path).path
        if path.endswith('/next'):
            with lock:j=jobs.pop(0) if jobs else None
            if j is None:time.sleep(.05)
            return self.respond(json.dumps({'job':j}).encode())
        if path.startswith('/payload/'):return self.respond(payloads[path.split('/')[-1]],'application/octet-stream')
        super().do_GET()
    def do_POST(self):
        body=self.rfile.read(int(self.headers.get('Content-Length',0)));path=urllib.parse.urlsplit(self.path).path
        if path.endswith('/complete'):
            v=json.loads(body);results[v['id']]=v
        else:
            name=path.split('/')[-1];results[name]={'bytes':body,'timings':json.loads(self.headers.get('X-Sharp-Timings','{}'))}
        self.respond(b'{"ok":true}')
def run():
    from playwright.sync_api import sync_playwright
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            b=p.chromium.launch(executable_path=shutil.which('chromium'),headless=True,args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1100,'height':650});page.on('pageerror',lambda err:print('PAGEERROR',err,flush=True));page.goto(f'http://127.0.0.1:{server.server_port}/viewer_gaussian.html?batch=1&worker=1')
            until=time.monotonic()+65
            while len(results)<len(all_jobs) and time.monotonic()<until:page.wait_for_timeout(100)
            b.close()
        assert len(results)==len(all_jobs),(len(results),len(all_jobs),list(results))
        refs={}
        for j in all_jobs:
            r=results[j['id']];mode=j.get('render_experiment','legacy');key=(bool(j.get('center_size')),j['url'])
            assert 'bytes' in r,(j['id'],r)
            a=np.frombuffer(r['bytes'],np.uint8).reshape(-1,4);assert np.any(a[:,:3]),j['id']
            if key not in refs:refs[key]=a.copy()
            diff=np.abs(a.astype(np.int16)-refs[key].astype(np.int16));print(j['id'],'MAE',diff.mean(),'max',diff.max(),'counts',{k:v for k,v in r['timings'].items() if k in ('sort_requests','texture_uploads','draw_calls','sort_worker_creations','right_texture_uploads')},flush=True)
            assert not np.any(diff),(j['id'],diff.mean(),diff.max())
            if mode=='single':assert r['timings']['right_texture_uploads']==0
            if not j['packed']:
                assert r['timings']['shared']==1 and r['timings']['packed']==0 and r['timings']['single_context']==0
                if j.get('center_size'):
                    assert np.array_equal(a[:640*192],refs[(False,j['url'])]),'PLY atlas stereo region differs from raw PLY'
                    assert np.any(a[640*192:,:3]),'PLY center image is empty'
        print('Real WebGL synthetic packed-frame parity and PLY fallback atlas passed')
    finally:server.shutdown()
if __name__=='__main__':run()
