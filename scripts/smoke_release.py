from pathlib import Path
import subprocess,tempfile,time,urllib.request,json,os,signal
root=Path(__file__).resolve().parents[1]
python=str(root/'.venv/bin/python');cli=str(root/'.venv/bin/reachystudio')
for index,profile in enumerate(['demo','cloud','local']):
 with tempfile.TemporaryDirectory() as d:
  db=Path(d)/'test.db'
  subprocess.run([python,str(root/'scripts/init_config.py'),'--profile',profile,'--db',str(db)],check=True,cwd=d)
  port=18861+index
  with (Path(d)/'web.log').open('w+') as log:
   proc=subprocess.Popen([cli,'web','--config-only','--db',str(db),'--port',str(port)],cwd=d,stdout=log,stderr=log,start_new_session=True)
   try:
    for _ in range(100):
     if proc.poll() is not None:raise RuntimeError(profile+' server exited')
     try:
      with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/config',timeout=1) as response: config=json.load(response)
      break
     except OSError:time.sleep(.1)
    else:raise RuntimeError('startup timed out')
    assert config['settings']['agent.openai_api_key']['is_set'] is False
    for path in ['/','/api/music','/api/voices']:
     with urllib.request.urlopen(f'http://127.0.0.1:{port}'+path,timeout=5) as response:
      assert response.status==200
      if path=='/':assert b'<title>ReachyStudio</title>' in response.read()
      if path=='/api/music':assert json.load(response)['tracks']==[]
      if path=='/api/voices':assert json.load(response)['voices']==[]
    # A second initialization must not overwrite user configuration.
    result=subprocess.run([python,str(root/'scripts/init_config.py'),'--db',str(db)],capture_output=True)
    assert result.returncode!=0
    print('PASS:',profile,'fresh init, HTTP console/config/music/voices, no-overwrite protection')
   finally:
    os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10)
